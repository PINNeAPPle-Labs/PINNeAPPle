"""Fixed-wall viscous Burgers mathematical reference: grouped parametric LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.burgers_conservative import (
    BurgersLedgerConfig,
    audit,
    initial,
    solve,
)

CASE_NAME = "burgers_fixed_wall_conservative"
FIELDS = {"u": "dimensionless"}


def config_for(g, o):
    return BurgersLedgerConfig(**g, **o)


def geometry(c):
    x = np.linspace(-1, 1, c.nx)
    u = initial(c, x)
    slope = -c.amplitude * np.pi * np.cos(np.pi * x) + 2 * np.pi * c.harmonic * np.cos(
        2 * np.pi * x
    )
    points = np.column_stack((x, np.zeros_like(x), u))
    n = np.column_stack((-slope, np.zeros_like(x), np.ones_like(x)))
    n /= np.linalg.norm(n, axis=1)[:, None]
    return points, n


def targets(r):
    x, t = np.meshgrid(r["x"], r["t"], indexing="ij")
    q = np.column_stack((x.ravel(), t.ravel(), np.zeros(x.size)))
    return q, r["u"].reshape(-1, 1)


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
                "time_axis_error",
                "recurrence_max",
                "mass_step_relative",
                "mass_global_relative",
                "energy_step_relative",
                "energy_global_relative",
                "energy_growth_relative",
                "boundary_max",
                "maximum_bound_violation",
                "odd_symmetry_max",
            )
        )
        > 1e-8
    ):
        raise ValueError("Conservative Burgers verification failed")
    # Coarse resolution may fail analytic accuracy; retain it for study.
    x, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        initial_curve=x,
        initial_velocity=x[:, 2],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle fixed-wall nodal conservative flux SSPRK2",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Dimensionless 1D viscous Burgers with homogeneous fixed endpoints, odd two-sine initial conditions. Embedding in 3 coordinates is mathematical graph/query context, not 3D CFD.",
                "production_approved": False,
                "representation": "Every native substep state, dt, saved indices; query (x,t,0), input initial (x,0,u0(x)). Parameter groups are initial-condition/viscosity groups, not physical CAD geometry.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Native Burgers archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * (c.n_save + 1), 1):
        raise ValueError("Prediction must cover full native query grid")
    u = predicted[:, 0].reshape(c.nx, c.n_save + 1)
    x = np.linspace(-1, 1, c.nx)
    dx = x[1] - x[0]
    u0 = initial(c, x)
    scale = max(float(np.max(abs(u0))), 1e-30)
    energy = 0.5 * dx * np.sum(u[1:-1] ** 2, axis=0)
    energy0 = 0.5 * dx * np.sum(u0[1:-1] ** 2)
    mass = dx * np.sum(u[1:-1], axis=0)
    mass0 = dx * np.sum(abs(u0[1:-1]))
    return {
        "boundary_relative": float(np.max(abs(u[[0, -1]])) / scale),
        "initial_relative": float(np.linalg.norm(u[:, 0] - u0) / np.linalg.norm(u0)),
        "maximum_bound_relative": float(max(0.0, np.max(abs(u)) - scale) / scale),
        "energy_growth_relative": float(max(0.0, np.diff(energy).max()) / energy0),
        "odd_symmetry_relative": float(np.max(abs(u + u[::-1])) / scale),
        "mass_symmetry_relative": float(np.max(abs(mass)) / mass0),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Conservative fixed-wall viscous Burgers mathematical benchmark",
        domain="academic nonlinear PDE",
        fields=FIELDS,
        field_scale=(1.0,),
        characteristic_length_m=2.0,
        tolerance=0.1,
        geometry_params={"nu": (0.018, 0.06), "amplitude": (0.70, 1.05), "harmonic": (-0.12, 0.18)},
        operating_params={"t_end": (0.8, 1.0)},
        reference={
            "name": "Conservative nodal SSPRK2 and independent generalized Cole-Hopf heat kernel",
            "implements": "solver",
            "provenance": "Dimensionless fixed-wall viscous Burgers mathematical solution, distinct periodic operator benchmark.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe case label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = BurgersLedgerConfig()
    results = {}
    configs = {
        label: replace(c, nx=n, max_step=0.0005)
        for label, n in (("space_coarse", 33), ("space_medium", 65), ("space_fine", 129))
    }
    configs.update(
        {
            label: replace(c, nx=65, max_step=dt)
            for label, dt in (
                ("time_coarse", 0.004),
                ("time_medium", 0.002),
                ("time_fine", 0.001),
                ("time_reference", 0.00025),
            )
        }
    )
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    with np.load(folder / "time_reference" / "native_fields.npz") as r:
        ref = r["u"]
    for label in ("time_coarse", "time_medium", "time_fine"):
        with np.load(folder / label / "native_fields.npz") as r:
            results[label]["time_fixed_grid_relative_l2"] = float(
                np.linalg.norm(r["u"] - ref) / np.linalg.norm(ref)
            )
    (folder / "results.json").write_text(
        json.dumps(
            {
                "resolutions": results,
                "space_refinement": "compare independent Cole-Hopf, fixed max_step .0005",
                "time_refinement": "compare independent finer-step discrete reference at same nx=65, not continuum error",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results
