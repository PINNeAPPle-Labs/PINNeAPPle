"""Civil block Darcy pressure, native data archive and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.heterogeneous_darcy3d import (
    LIMITATIONS,
    DarcyConfig,
    audit,
    ledger,
    solve,
)

CASE_NAME = "heterogeneous_darcy3d"
FIELDS = {"pressure_pa": "Pa"}


def config_for(g, o):
    return DarcyConfig(**g, **o)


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
    return r["centers_m"].reshape(-1, 3), r["pressure_pa"].reshape(-1, 1)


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
                "local_mass_relative",
                "global_mass_relative",
                "pressure_work_relative",
                "lateral_flux_relative",
                "flux_archive_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native Darcy flux/pressure-work conservation failed")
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
                "solver": "Native sparse cell-centred 3D harmonic TPFA",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Pressure gauge Pa at true orthogonal cell centers, x-inlet pressure drop Pa/x-outlet zero gauge, no-flow four walls. Aligned diagonal permeability m², signed face flux m³/s, source s^-1.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-5)
        ):
            raise ValueError("Native Darcy archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny * c.nz, 1):
        raise ValueError("Pressure must cover complete rock-block grid")
    return ledger(c, predicted.reshape(c.nx, c.ny, c.nz))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil heterogeneous aligned-anisotropic 3D Darcy pressure block",
        domain="civil porous reservoir laboratory",
        fields=FIELDS,
        field_scale=(200000.0,),
        characteristic_length_m=12.0,
        tolerance=0.1,
        geometry_params={
            "length_m": (10.0, 14.0),
            "width_m": (5.0, 7.0),
            "height_m": (3.0, 5.0),
            "permeability_m2": (1.5e-13, 2.5e-13),
            "contrast": (2.0, 4.0),
            "anisotropy_y": (0.4, 0.7),
            "anisotropy_z": (0.18, 0.35),
        },
        operating_params={"viscosity_pa_s": (0.0008, 0.0012), "pressure_drop_pa": (1.5e5, 2.5e5)},
        reference={
            "name": "Native conservative 3D TPFA and analytic uniform/layered/manufactured controls",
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
    c = DarcyConfig()
    results = {}
    for n in (1, 2, 3):
        for mode in ("heterogeneous", "manufactured", "layered", "uniform"):
            conf = replace(c, nx=12 * n, ny=8 * n, nz=6 * n, mode=mode)
            label = f"{mode}_{n}"
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
            results[label] = audit_native(
                folder / label / "native_fields.npz", {}, {}, q, y, config=conf
            )
    gates = {}
    for k in ("inflow_m3_s", "outflow_m3_s", "dissipation_w", "mean_transverse_velocity_m_s"):
        a, b = results["heterogeneous_2"][k], results["heterogeneous_3"][k]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[k] = {"relative_change": rel, "threshold": 0.05, "passed": rel <= 0.05}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolution": results, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results, gates
