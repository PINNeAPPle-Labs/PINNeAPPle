"""Actual civil electric furnace solid thermal shell reference and LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_electric_furnace_shell import (
    LIMITATIONS,
    FurnaceConfig,
    analytic_box_control,
    assemble_grid,
    audit,
    build_mesh,
    solve,
)

CASE_NAME = "civil_electric_furnace_shell"
FIELDS = {"rise_quarter_k": "K", "rise_half_k": "K", "rise_final_k": "K"}


def config_for(g, o):
    return FurnaceConfig(**g, **o)


def geometry(r):
    return np.vstack((r["outer_points_m"], r["inner_points_m"])), np.vstack(
        (r["outer_normals"], r["inner_normals"])
    )


def targets(c, r):
    T = r["temperature_k"] - c.ambient_k
    return r["points_m"], np.column_stack(
        [T[k] for k in (c.n_steps // 4, c.n_steps // 2, c.n_steps)]
    )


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
                "local_energy_relative",
                "global_energy_relative",
                "radiant_node_balance_relative",
                "surface_physics_relative",
                "volume_relative",
                "initial_max_error_k",
            )
        )
        > 1e-6
    ):
        raise ValueError("Native electric shell conduction/radiant exchange verification failed")
    p, n = geometry(r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.r_[
            np.zeros(len(r["outer_points_m"]), int), np.ones(len(r["inner_points_m"]), int)
        ],
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native conservative 3D solid FV implicit conduction and nonlinear diffuse radiant node, surface heat flux lagged in time",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "representation": "True active solid centers, refractory/insulation/casing/door/sample tags, physical heat capacity and volume, initial inner and outer face centers and normals, electrical power/temperature/radiant node/heat flux histories. Three temperature-rise snapshots.",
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
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native electric shell archive/data mismatch")
        return audit(c, r)


def predicted_ledger(c, predicted):
    ax, _, reg = build_mesh(c)
    m = assemble_grid(ax, reg)
    if predicted.shape != (len(m["capacity"]), 3) or not np.all(np.isfinite(predicted)):
        raise ValueError("Complete native solid grid snapshots needed")
    t = c.duration_s * np.array([0.25, 0.5, 1.0])
    energy = np.sum(m["capacity"][:, None] * predicted, axis=0)
    input_e = c.power_w * np.minimum(t, c.heat_fraction * c.duration_s)
    return {
        "below_ambient_k": float(max(0, -np.min(predicted))),
        "inventory_excess_relative": float(
            max(0, np.max(energy - input_e)) / max(np.max(input_e), 1.0)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil electric solid chamber shell, door and sample warmup/cooldown",
        domain="civil heat-treatment chamber thermal research",
        fields=FIELDS,
        field_scale=(50.0, 50.0, 50.0),
        characteristic_length_m=1.2,
        tolerance=0.1,
        geometry_params={
            "cavity_length_m": (1.05, 1.35),
            "cavity_width_m": (0.75, 0.95),
            "cavity_height_m": (0.65, 0.85),
            "refractory_m": (0.065, 0.085),
            "insulation_m": (0.085, 0.115),
            "sample_fraction": (0.30, 0.42),
        },
        operating_params={
            "ambient_k": (292.0, 300.0),
            "power_w": (2800.0, 4200.0),
            "duration_s": (6000.0, 8000.0),
            "outer_h_w_m2k": (6.0, 10.0),
            "heat_fraction": (0.5, 0.7),
        },
        reference={
            "name": "Native active solid FV conduction, exact prescribed electric input and conservative nonlinear surface exchange",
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
    r = {}
    c = FurnaceConfig()
    for label, n, N in (
        ("coarse", 1, 240),
        ("medium", 2, 240),
        ("fine", 3, 240),
        ("time_coarse", 1, 60),
        ("time_medium", 1, 120),
        ("time_fine", 1, 240),
        ("time_ref", 1, 480),
    ):
        conf = replace(c, n=n, n_steps=N)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        r[label] = audit_native(folder / label / "native_fields.npz", {}, {}, q, y, config=conf)
        r[label]["solid_cells"] = len(q)
    with np.load(folder / "time_ref" / "native_fields.npz") as a:
        reference = a["target"]
    for label in ("time_coarse", "time_medium", "time_fine"):
        with np.load(folder / label / "native_fields.npz") as a:
            y = a["target"]
        r[label]["snapshot_time_relative_l2"] = float(
            np.linalg.norm(y - reference) / np.linalg.norm(reference)
        )
    for n in (6, 12, 24):
        r[f"analytic_box_{n}"] = analytic_box_control(n, 160)
    gates = {}
    for k in (
        "ambient_loss_j",
        "stored_energy_j",
        "sample_peak_k",
        "sample_final_mean_k",
        "door_peak_k",
        "outer_peak_k",
    ):
        a, b = r["medium"][k], r["fine"][k]
        if k.endswith("_k"):
            a -= c.ambient_k
            b -= c.ambient_k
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
