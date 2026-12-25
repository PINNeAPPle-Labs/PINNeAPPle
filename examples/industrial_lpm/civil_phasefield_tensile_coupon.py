"""Civil unnotched phase-field tensile coupon grouped surrogate."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_phasefield_tensile_coupon import (
    PhaseCouponConfig,
    audit,
    field_diagnostics,
    geometry_operators,
    solve,
)

CASE_NAME = "civil_phasefield_tensile_coupon"
FIELDS = {"ux_m": "m", "uy_m": "m", "damage": "1"}


def config_for(g, o):
    return PhaseCouponConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    y = np.linspace(0, c.height, 17)
    p = np.vstack(
        (
            np.column_stack((x, 0 * x, 0 * x)),
            np.column_stack((x, 0 * x + c.height, 0 * x)),
            np.column_stack((0 * y, y, 0 * y)),
            np.column_stack((0 * y + c.length, y, 0 * y)),
        )
    )
    return p, np.repeat([[0.0, -1, 0], [0.0, 1, 0], [-1.0, 0, 0], [1.0, 0, 0]], 17, axis=0)


def targets(r):
    p = r["points"]
    return np.column_stack((p, np.zeros(len(p)))), np.column_stack(
        (r["displacement_history"][-1], r["damage_history"][-1])
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "elastic_residual_relative",
                "force_relative",
                "boundary_relative",
                "phase_residual_relative",
                "elastic_energy_relative",
                "damage_bound_violation",
                "history_lower_violation",
                "irreversibility_violation",
            )
        )
        > 1e-6
    ):
        raise ValueError(f"Native AT2 balance failed: {d}")
    if (
        max(
            d.get(k, 0)
            for k in (
                "homogeneous_damage_abs_error",
                "homogeneous_displacement_abs_error",
                "homogeneous_reaction_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError("Independent homogeneous solution failed")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = targets(r)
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
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native 2D P1 staggered plane-strain AT2 history model",
                "scope": "Unnotched civil material coupon at small prescribed tensile strain; total undegraded elastic energy drive, no tension/compression split, finite residual stiffness 1e-8, zero flux on damage, no sharp crack propagation or failure qualification.",
                "representation": "Actual 2D triangular mesh, incremental displacement/damage/driving field and convergence iterations; z=0 display.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config or config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {
            k: a[k]
            for k in (
                "points",
                "triangles",
                "damage_history",
                "driving_history",
                "displacement_history",
                "iterations",
            )
        }
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Archived AT2 target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    op = geometry_operators(c)
    u = predicted[:, :2]
    ph = predicted[:, 2]
    eps = np.einsum("eij,ej->ei", op[4], u.ravel()[op[6]])
    H = 0.5 * np.einsum("ei,ij,ej->e", eps, op[5], eps)
    return field_diagnostics(c, u, ph, H, c.strain * c.height, op)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil laboratory diffuse material coupon",
        domain="civil static plane-strain tensile coupon",
        fields=FIELDS,
        field_scale=(1e-5, 1e-4, 0.2),
        characteristic_length_m=0.24,
        tolerance=0.1,
        geometry_params={"length": (0.10, 0.14), "height": (0.20, 0.28)},
        operating_params={
            "E": (25e9, 35e9),
            "nu": (0.10, 0.24),
            "Gc": (450.0, 650.0),
            "l0": (0.02, 0.028),
            "strain": (0.00025, 0.00035),
        },
        reference={
            "name": "Native P1 AT2 staggered history solve and homogeneous independent control",
            "implements": "solver",
            "provenance": "Only civil unnotched small-strain tension; diffuse scalar damage not sharp crack or fracture qualification.",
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
    c = PhaseCouponConfig()
    cases = {f"grid_{n}": replace(c, nx=n, ny=2 * n) for n in (5, 10, 15, 20)}
    cases.update({f"load_steps_{n}": replace(c, steps=n) for n in (3, 6, 12)})
    cases["homogeneous"] = replace(c, nu=0)
    cases["zero_load"] = replace(c, strain=0, nu=0)
    results = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[name] = d
    gates = {}
    for key in (
        "reaction_n_per_m",
        "damage_mean",
        "damage_max",
        "elastic_energy_j_per_m",
        "damage_energy_j_per_m",
    ):
        for label, a, b in (
            ("mesh", "grid_15", "grid_20"),
            ("increments", "load_steps_6", "load_steps_12"),
        ):
            change = abs(results[a][key] - results[b][key]) / max(abs(results[b][key]), 1e-20)
            gates[label + "_" + key] = {
                "relative_change": change,
                "threshold": 0.03,
                "passed": change <= 0.03,
            }
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Unnotched diffuse damage only; load increment sensitivity is not dynamic time convergence.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
