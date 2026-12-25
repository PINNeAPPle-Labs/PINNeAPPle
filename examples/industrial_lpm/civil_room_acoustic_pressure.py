"""Civil low-amplitude room scalar pressure, actual FV and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_room_acoustic_pressure import (
    LIMITATIONS,
    RoomAcousticConfig,
    audit,
    ledger,
    solve,
)

CASE_NAME = "civil_room_acoustic_pressure"
FIELDS = {"pressure_real_pa": "Pa", "pressure_imag_pa": "Pa"}


def config_for(g, o):
    return RoomAcousticConfig(**g, **o)


def geometry(c):
    L = (c.length_m, c.width_m, c.height_m)
    N = (c.nx, c.ny, c.nz)
    pts = []
    norm = []
    for axis in range(3):
        b, d = [i for i in range(3) if i != axis]
        Y, Z = np.meshgrid(
            (np.arange(N[b]) + 0.5) * L[b] / N[b],
            (np.arange(N[d]) + 0.5) * L[d] / N[d],
            indexing="ij",
        )
        for side in (0, 1):
            p = np.zeros((Y.size, 3))
            p[:, axis] = side * L[axis]
            p[:, b] = Y.ravel()
            p[:, d] = Z.ravel()
            v = np.zeros_like(p)
            v[:, axis] = 2 * side - 1
            pts.append(p)
            norm.append(v)
    return np.vstack(pts), np.vstack(norm)


def targets(c, r):
    p = r["pressure_rms_pa"].ravel()
    return r["centers_m"].reshape(-1, 3), np.column_stack((p.real, p.imag))


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    if (
        max(
            d[k]
            for k in (
                "local_helmholtz_relative",
                "global_flux_relative",
                "complex_identity_relative",
                "passive_power_relative",
                "face_archive_relative",
                "negative_dissipation_w",
                "pressure_scope_excess_pa",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native civil room harmonic pressure balance failed")
    p, n = geometry(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native 3D complex finite volume passive Robin and bulk-loss scalar Helmholtz",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "SI room centers and wall faces, RMS harmonic real/imag pressure Pa, source Pa/m², integrated gradient flux and wall pressure, native passive acoustic work/dissipation. No audible audio sequence.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-9)
        ):
            raise ValueError("Native civil room acoustic archive/data mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny * c.nz, 2) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite complex room pressure grid required")
    p = (predicted[:, 0] + 1j * predicted[:, 1]).reshape(c.nx, c.ny, c.nz)
    return ledger(c, p)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil low-amplitude audible rectangular room scalar pressure",
        domain="civil indoor room acoustics laboratory",
        fields=FIELDS,
        field_scale=(0.01, 0.01),
        characteristic_length_m=4.8,
        tolerance=0.1,
        geometry_params={"length_m": (4.2, 5.4), "width_m": (3.2, 4.0), "height_m": (2.5, 3.0)},
        operating_params={
            "frequency_hz": (65.0, 95.0),
            "wall_admittance": (0.04, 0.08),
            "bulk_loss": (0.12, 0.2),
            "source_pa_m2": (0.004, 0.008),
        },
        reference={
            "name": "Native complex passive room FV and independent rigid-wall cosine manufactured solution",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = {}
    c = RoomAcousticConfig()
    for n in (1, 2, 3):
        for control in (False, True):
            conf = replace(
                c,
                nx=8 * n,
                ny=7 * n,
                nz=6 * n,
                manufactured=control,
                wall_admittance=0.0 if control else c.wall_admittance,
            )
            label = ("manufactured_" if control else "room_") + str(n)
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
            r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    gates = {}
    for k in (
        "pressure_rms_mean_pa",
        "pressure_rms_max_pa",
        "source_work_w",
        "bulk_dissipation_w",
        "wall_dissipation_w",
    ):
        a, b = r["room_2"][k], r["room_3"][k]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[k] = {"relative_change": rel, "threshold": 0.05, "passed": rel <= 0.05}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions": r, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return r, gates
