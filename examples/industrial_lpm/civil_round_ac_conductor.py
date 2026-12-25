"""Actual low-frequency round conductor radial solution and LPM snapshots."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_round_ac_conductor import (
    LIMITATIONS,
    ConductorConfig,
    audit,
    mesh,
    solve,
)

CASE_NAME = "civil_round_ac_conductor"
FIELDS = {"current_real_a_m2": "A/m²", "current_imag_a_m2": "A/m²", "joule_w_m3": "W/m³"}


def config_for(g, o):
    return ConductorConfig(**g, **o)


def geometry(c):
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    cs = np.column_stack((np.cos(theta), np.sin(theta)))
    z = np.linspace(0, c.length_m, 9)
    points = np.vstack([np.column_stack((c.radius_m * cs, np.full(len(theta), v))) for v in z])
    normals = np.tile(np.column_stack((cs, np.zeros(len(theta)))), (len(z), 1))
    return points, normals


def targets(c, r):
    rad = r["radius_m"]
    J = r["current_density_a_m2"]
    # Actual axisymmetric radial query line at the central cross-section;
    # cylindrical exterior point cloud represents initial geometry.
    q = np.column_stack((rad, np.zeros_like(rad), np.full_like(rad, c.length_m / 2)))
    return q, np.column_stack((J.real, J.imag, r["joule_w_m3"]))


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
                "total_current_relative",
                "local_maxwell_relative",
                "ampere_surface_relative",
                "constitutive_relative",
                "joule_archive_relative",
                "derivative_archive_relative",
                "magnetic_archive_relative",
                "complex_power_relative",
            )
        )
        > 1e-8
        or max(d["analytic_current_relative_l2"], d["analytic_impedance_relative"]) > 0.01
    ):
        raise ValueError("Native AC conductor verification failed")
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
                "solver": "Native cylindrical complex RMS finite volumes",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "SI radius, true annular cross-sectional area, E and J RMS complex, H at radial faces, volumetric Joule loss; one radial query line, no 3D FEM or end effects.",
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
            raise ValueError("Native conductor archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.n, 3) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite radial query needed")
    _, _, A, _ = mesh(c)
    J = predicted[:, 0] + 1j * predicted[:, 1]
    Q = predicted[:, 2]
    true_Q = abs(J) ** 2 / c.sigma_s_m
    return {
        "current_relative": float(abs(np.sum(J * A) - c.current_rms_a) / c.current_rms_a),
        "joule_constitutive_relative": float(
            np.sum(A * abs(Q - true_Q)) / max(np.sum(A * true_Q), 1e-30)
        ),
        "negative_joule_relative": float(
            np.sum(A * np.maximum(0, -Q)) / max(np.sum(A * abs(Q)), 1e-30)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil low-frequency AC round conductor internal RMS losses",
        domain="civil electrical conductor laboratory",
        fields=FIELDS,
        field_scale=(2e4, 2e4, 10.0),
        characteristic_length_m=0.40,
        tolerance=0.1,
        geometry_params={
            "radius_m": (0.006, 0.016),
            "length_m": (0.30, 0.55),
            "sigma_s_m": (3.5e7, 6.0e7),
        },
        operating_params={"frequency_hz": (45.0, 65.0), "current_rms_a": (3.0, 8.0)},
        reference={
            "name": "Native annular FV independent cylindrical modified-Bessel RMS reference",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = ConductorConfig()
    r = {}
    for n in (16, 32, 64, 128):
        conf = replace(c, n=n)
        label = f"rings_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    for f in (0.1, 50.0, 60.0, 100.0):
        conf = replace(c, n=64, frequency_hz=f)
        label = f"frequency_{f}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
    gates = {}
    for k in (
        "resistance_ohm_per_m",
        "reactance_ohm_per_m",
        "joule_w_per_m",
        "peak_current_density_a_m2",
    ):
        a, b = r["rings_64"][k], r["rings_128"][k]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[k] = {"relative_change": rel, "threshold": 0.05, "passed": rel <= 0.05}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions_and_frequency": r, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return r, gates
