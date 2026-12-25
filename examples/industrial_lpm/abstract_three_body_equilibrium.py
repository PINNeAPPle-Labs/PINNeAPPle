"""Dimensionless academic local equilibrium exercise, native archive and LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_three_body_equilibrium import (
    LIMITATIONS,
    EquilibriumConfig,
    audit,
    equilibrium,
    initial,
    jacobi,
    solve,
)

CASE_NAME = "abstract_three_body_equilibrium"
FIELDS = {"dx": "1", "dy": "1", "vx": "1", "vy": "1"}


def config_for(g, o):
    return EquilibriumConfig(**g, **o)


def geometry(c):
    # Static abstract triangle, sampled edges: initial point is a feature,
    # never the solved state. Generic LPM XYZ slots are dimensionless.
    e = equilibrium(c)
    vertices = np.array([[-c.mass_fraction, 0, 0], [1 - c.mass_fraction, 0, 0], [e[0], e[1], 0]])
    alpha = np.linspace(0, 1, 33, endpoint=False)[:, None]
    p = np.vstack([(1 - alpha) * vertices[i] + alpha * vertices[(i + 1) % 3] for i in range(3)])
    return p, np.tile([0.0, 0.0, 1.0], (len(p), 1))


def targets(c, r):
    t = r["time"]
    return np.column_stack((t, np.zeros_like(t), np.zeros_like(t))), r["state"]


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    if (
        max(d["initial_relative"], d["midpoint_residual_scaled"], d["jacobi_archive_error"]) > 1e-8
        or d["reference_relative_l2"] > 0.02
        or d["jacobi_drift_scaled"] > 0.001
    ):
        raise ValueError("Native abstract equilibrium numerical verification failed")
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
                "solver": "Implicit midpoint, independent DOP853 comparator",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "Dimensionless static triangle and time query; generic coordinate slots are not SI meters. Output displacement relative to abstract equilibrium and dimensionless velocities.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Native dimensionless archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.n_steps + 1, 4) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete finite academic time series required")
    scale = max(np.linalg.norm(initial(c)), 0.01)
    C = jacobi(c, predicted)
    C0 = jacobi(c, initial(c))
    return {
        "initial_relative": float(np.linalg.norm(predicted[0] - initial(c)) / scale),
        "jacobi_drift_scaled": float(np.max(abs(C - C0)) / scale**2),
        "local_displacement_excess": float(
            max(0, np.max(np.linalg.norm(predicted[:, :2], axis=1)) - 0.20)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract dimensionless three-body equilibrium perturbation exercise",
        domain="academic numerical mechanics",
        fields=FIELDS,
        field_scale=(0.025, 0.025, 0.025, 0.025),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={
            "mass_fraction": (0.020, 0.035),
            "dx": (0.006, 0.018),
            "dy": (-0.018, -0.006),
        },
        operating_params={"duration": (1.5, 2.5)},
        reference={
            "name": "Bounded abstract equilibrium midpoint and independent DOP853",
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
    c = EquilibriumConfig()
    results = {}
    for n in (20, 40, 80, 160):
        conf = replace(c, n_steps=n)
        label = f"steps_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    (folder / "results.json").write_text(
        json.dumps({"time_refinement": results, "scope": LIMITATIONS}, indent=2, allow_nan=False)
        + "\n"
    )
    return results
