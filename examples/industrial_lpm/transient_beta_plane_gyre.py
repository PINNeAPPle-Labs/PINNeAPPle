"""Idealized transient beta-plane gyre: archived fields and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.transient_beta_plane_gyre import (
    LIMITATIONS,
    TransientGyreConfig,
    audit,
    grid,
    solve,
)

CASE_NAME = "transient_beta_plane_gyre"
FIELDS = {"psi_startup_m2_s": "m²/s", "psi_step_m2_s": "m²/s", "psi_shutdown_m2_s": "m²/s"}


def config_for(g, o):
    return TransientGyreConfig(**g, **o)


def geometry(c):
    x, y, *_ = grid(c)
    # Basin boundary point cloud; all input initial/forcing/material
    # parameters passed explicitly by the case contract, not future fields.
    p = np.vstack(
        (
            np.column_stack((x, np.zeros_like(x), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, c.width_m), np.zeros_like(x))),
            np.column_stack((np.zeros_like(y), y, np.zeros_like(y))),
            np.column_stack((np.full_like(y, c.length_m), y, np.zeros_like(y))),
        )
    )
    n = np.vstack(
        (
            np.tile([0.0, -1.0, 0.0], (len(x), 1)),
            np.tile([0.0, 1.0, 0.0], (len(x), 1)),
            np.tile([-1.0, 0.0, 0.0], (len(y), 1)),
            np.tile([1.0, 0.0, 0.0], (len(y), 1)),
        )
    )
    return p, n


def targets(c, r):
    X, Y = np.meshgrid(r["x_m"], r["y_m"], indexing="ij")
    q = np.column_stack((X.ravel(), Y.ravel(), np.zeros(X.size)))
    P = c.scales()[1]
    p = r["psi_dimensionless"]
    y = np.column_stack(
        (p[c.n_steps // 4].ravel() * P, p[c.n_steps // 2].ravel() * P, p[-1].ravel() * P)
    )
    return q, y


def simulate_native(g, o, folder, *, config=None, manufactured=False):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c, manufactured=manufactured)
    d = audit(c, r, manufactured=manufactured)
    if (
        max(
            d[k]
            for k in (
                "boundary_psi_relative",
                "native_field_replay_relative",
                "transport_divergence_scaled",
                "wall_normal_velocity_scaled",
                "vorticity_equation_relative",
                "circulation_step_relative",
                "circulation_global_relative",
                "energy_step_relative",
                "energy_global_relative",
                "beta_work_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("Native transient idealized gyre conservation failed")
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
                "solver": "PINNeAPPle centered/skew beta-plane vorticity midpoint",
                "configuration": asdict(c),
                "diagnostics": d,
                "manufactured": manufactured,
                "scope": LIMITATIONS,
                "production_approved": False,
                "target_times_days": [c.duration_days / 4, c.duration_days / 2, c.duration_days],
                "representation": "Physical x/y planar basin, native ψ dimensionless scale, SI vorticity and edge-normal velocity, initial and full time history, forcing midpoints; spatial LPM queries three declared ψ snapshots. No real geospatial ocean.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, manufactured=False):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native basin archive/dataset mismatch")
        return audit(c, r, manufactured=manufactured)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny, 3):
        raise ValueError("Prediction must cover complete physical basin query grid")
    _, _, _, dx, dy = grid(c)
    P = c.scales()[1]
    p = predicted.reshape(c.nx, c.ny, 3) / P
    wall = max(float(np.max(abs(p[[0, -1], :, :]))), float(np.max(abs(p[:, [0, -1], :]))))
    u = -np.diff(p, axis=1) / dy
    v = np.diff(p, axis=0) / dx
    no_normal = float(max(np.max(abs(u[[0, -1], :, :])), np.max(abs(v[:, [0, -1], :]))))
    E = (
        0.5
        * dx
        * dy
        * (
            np.sum(np.diff(p, axis=0) ** 2, axis=(0, 1)) / dx**2
            + np.sum(np.diff(p, axis=1) ** 2, axis=(0, 1)) / dy**2
        )
    )
    ratio = np.exp(-2 * c.friction_s_inv * c.duration_days * 86400 / 2)
    # At shutdown forcing is zero; exact continuous energy decays exponentially.
    decay = abs(E[-1] - E[1] * ratio) / max(E[1], 1e-30)
    return {
        "wall_psi_scaled": wall,
        "wall_normal_transport_scaled": no_normal,
        "shutdown_energy_decay_relative": float(decay),
        "shutdown_energy_growth_relative": float(max(0.0, E[-1] - E[1]) / max(E[1], 1e-30)),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Idealized transient linear barotropic beta-plane gyre",
        domain="academic ocean circulation",
        fields=FIELDS,
        field_scale=(100000.0, 100000.0, 100000.0),
        characteristic_length_m=8e5,
        tolerance=0.1,
        geometry_params={
            "length_m": (7e5, 9e5),
            "width_m": (4.5e5, 5.8e5),
            "initial_amplitude": (-0.07, -0.02),
        },
        operating_params={
            "beta_m_inv_s_inv": (1e-11, 1.8e-11),
            "friction_s_inv": (0.8e-6, 1.4e-6),
            "wind_stress_pa": (0.07, 0.13),
            "density_kg_m3": (1010.0, 1040.0),
            "depth_m": (400.0, 600.0),
            "duration_days": (14.0, 22.0),
            "step_fraction": (0.4, 0.7),
        },
        reference={
            "name": "Native linear transient beta-plane midpoint, exact manufactured continuous mode",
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
    c = TransientGyreConfig()
    results = {}
    for label, nx, ny in (("coarse", 33, 17), ("medium", 65, 33), ("fine", 97, 49)):
        conf = replace(c, nx=nx, ny=ny, n_steps=80)
        for manufactured in (False, True):
            key = ("manufactured_" if manufactured else "wind_") + label
            _, _, q, y = simulate_native(
                {}, {}, folder / key, config=conf, manufactured=manufactured
            )
            results[key] = audit_native(
                folder / key / "native_fields.npz",
                {},
                {},
                q,
                y,
                config=conf,
                manufactured=manufactured,
            )
    for label, n in (
        ("time_coarse", 20),
        ("time_medium", 40),
        ("time_fine", 80),
        ("time_reference", 160),
    ):
        conf = replace(c, n_steps=n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    with np.load(folder / "time_reference" / "native_fields.npz") as a:
        ref = a["psi_dimensionless"]
    for label in ("time_coarse", "time_medium", "time_fine"):
        with np.load(folder / label / "native_fields.npz") as a:
            v = a["psi_dimensionless"]
        ratio = (len(ref) - 1) // (len(v) - 1)
        results[label]["time_fixed_grid_relative_l2"] = float(
            np.linalg.norm(v - ref[::ratio]) / np.linalg.norm(ref[::ratio])
        )
    gates = {}
    for key in (
        "peak_abs_psi_m2_s",
        "final_abs_psi_m2_s",
        "friction_dissipation_j",
        "wind_work_j",
        "peak_face_speed_m_s",
    ):
        a, b = results["wind_medium"][key], results["wind_fine"][key]
        rel = abs(a - b) / max(abs(b), 1e-30)
        gates[key] = {"relative_change": rel, "threshold": 0.10, "passed": rel <= 0.10}
    (folder / "results.json").write_text(
        json.dumps(
            {"resolutions": results, "sensitivity": gates, "scope": LIMITATIONS},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return results, gates
