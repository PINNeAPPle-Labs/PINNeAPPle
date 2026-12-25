"""Transient rectangular pressure-driven 3D duct: native archive and grouped LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.transient_rectangular_duct import (
    LIMITATIONS,
    TransientDuctConfig,
    audit,
    solve,
)

CASE_NAME = "transient_rectangular_duct"
FIELDS = {
    "startup_axial_m_s": "m/s",
    "step_axial_m_s": "m/s",
    "shutdown_axial_m_s": "m/s",
    "active_midpoint_pressure_pa": "Pa",
}


def config_for(g, o):
    return TransientDuctConfig(**g, **o)


def surfaces(c):
    dims = np.array([c.nx, c.ny, c.nz])
    size = np.array([c.length_m, c.height_m, c.width_m])
    h = size / dims
    points = []
    normals = []
    groups = []
    vertices = []
    tri = []
    for d in range(3):
        a, b = [k for k in range(3) if k != d]
        for sign in (-1, 1):
            n = np.zeros(3)
            n[d] = sign
            for ia in range(dims[a]):
                for ib in range(dims[b]):
                    base = np.zeros(3)
                    base[d] = size[d] if sign > 0 else 0.0
                    base[a] = ia * h[a]
                    base[b] = ib * h[b]
                    v = np.tile(base, (4, 1))
                    v[[1, 2], a] += h[a]
                    v[[2, 3], b] += h[b]
                    i = len(vertices)
                    vertices.extend(v)
                    if np.dot(np.cross(v[1] - v[0], v[2] - v[0]), n) > 0:
                        tri.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])
                    else:
                        tri.extend([(i, i + 2, i + 1), (i, i + 3, i + 2)])
                    points.append(v.mean(axis=0))
                    normals.append(n)
                    groups.append((1 if sign < 0 else 2) if d == 0 else 0)
    return (
        np.asarray(points),
        np.asarray(normals),
        np.asarray(groups),
        np.asarray(vertices),
        np.asarray(tri),
    )


def targets(c, r):
    q = r["coordinates_dimensionless"].reshape(-1, 3) * c.length_m
    scale = c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    v = r["velocity_dimensionless"]
    k1 = c.n_steps // 4
    k2 = c.n_steps // 2
    p = r["pressure_mid_dimensionless"][k1 - 1] * c.inlet_pressure_pa
    y = np.column_stack(
        (
            v[k1, ..., 0].ravel() * scale,
            v[k2, ..., 0].ravel() * scale,
            v[-1, ..., 0].ravel() * scale,
            p.ravel(),
        )
    )
    return q, y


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
                "momentum_relative",
                "continuity_max",
                "wall_face_error",
                "cell_replay_error",
                "global_flux_relative",
                "energy_step_relative",
                "energy_global_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError("Native transient pressure-driven Stokes evidence failed")
    x, n, groups, v, t = surfaces(c)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=groups,
        vertices_m=v,
        surface_triangles=t,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle 3D transient staggered Stokes midpoint",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "target_times": {
                    "startup_s": c.duration_s / 4,
                    "step_s": c.duration_s / 2,
                    "shutdown_s": c.duration_s,
                    "pressure_active_midpoint_s": c.duration_s / 4 - c.duration_s / (2 * c.n_steps),
                },
                "representation": "Actual 3D face velocities at every endpoint, pressure midpoint fields, initial rest and applied level events; model queries fixed spatial cells at 3 declared axial snapshots and active pressure midpoint. Envelope opening facets carry distinct groups, not no-slip walls.",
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
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-9)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Native transient duct archive/dataset mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    if predicted.shape != (c.nx * c.ny * c.nz, 4):
        raise ValueError("Prediction must cover full native spatial grid")
    f = predicted.reshape(c.nx, c.ny, c.nz, 4)
    v = f[..., :3]
    # Exact developed symmetry and sectional mass conservation in each
    # declared time snapshot, not full learned local field/time residual.
    flux = v.sum(axis=(1, 2))
    vscale = c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    fluxscale = max(float(np.max(abs(flux))), 1e-30)
    section = float(np.max(np.ptp(flux, axis=0)) / fluxscale)
    mirror = max(float(np.max(abs(v - np.flip(v, axis=d)))) for d in (1, 2)) / vscale
    axial = float(np.max(np.ptp(v, axis=0)) / vscale)
    e = np.sum(v * v, axis=(0, 1, 2))
    decay = float(max(0.0, e[-1] - e[1]) / max(e[1], 1e-30))
    x = (np.arange(c.nx) + 0.5) / c.nx
    p_ref = c.inlet_pressure_pa * (1 - x)[:, None, None]
    pressure = float(np.sqrt(np.mean((f[..., 3] - p_ref) ** 2)) / c.inlet_pressure_pa)
    return {
        "section_flux_relative": section,
        "mirror_relative": mirror,
        "axial_invariance_relative": axial,
        "shutdown_energy_growth_relative": decay,
        "negative_axial_relative": float(max(0.0, -v.min()) / vscale),
        "active_pressure_exact_relative": pressure,
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil transient 3D rectangular pressure-driven duct",
        domain="civil laboratory viscous duct",
        fields=FIELDS,
        field_scale=(0.00003, 0.00003, 0.00003, 0.005),
        characteristic_length_m=0.12,
        tolerance=0.1,
        geometry_params={
            "length_m": (0.11, 0.14),
            "height_m": (0.075, 0.095),
            "width_m": (0.075, 0.10),
        },
        operating_params={
            "inlet_pressure_pa": (0.003, 0.006),
            "viscosity_pa_s": (1.8, 2.4),
            "density_kg_m3": (950.0, 1050.0),
            "duration_s": (0.8, 1.5),
            "step_fraction": (0.4, 0.7),
        },
        reference={
            "name": "Native 3D transient Stokes midpoint and independent developed rectangular Fourier solution",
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
    c = TransientDuctConfig()
    configs = {
        label: replace(c, nx=6 * n, ny=6 * n, nz=4 * n, n_steps=64)
        for label, n in (("space_coarse", 1), ("space_medium", 2), ("space_fine", 3))
    }
    configs.update(
        {
            label: replace(c, n_steps=n)
            for label, n in (
                ("time_coarse", 16),
                ("time_medium", 32),
                ("time_fine", 64),
                ("time_reference", 128),
            )
        }
    )
    results = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    with np.load(folder / "time_reference" / "native_fields.npz") as a:
        ref = a["velocity_dimensionless"]
    for label in ("time_coarse", "time_medium", "time_fine"):
        with np.load(folder / label / "native_fields.npz") as a:
            v = a["velocity_dimensionless"]
        ratio = (len(ref) - 1) // (len(v) - 1)
        results[label]["time_fixed_grid_relative_l2"] = float(
            np.linalg.norm(v - ref[::ratio]) / np.linalg.norm(ref[::ratio])
        )
    gates = {}
    for key in ("peak_flow_m3_s", "pressure_work_j", "viscous_dissipation_j", "peak_speed_m_s"):
        a, b = results["space_medium"][key], results["space_fine"][key]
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
