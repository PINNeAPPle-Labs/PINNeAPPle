"""Synthetic academic Heston PDE reference and mathematical LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_heston_pde import (
    HestonConfig,
    audit,
    solve,
)

CASE_NAME = "academic_heston_pde"
FIELDS = {
    "half_tau_call_over_strike": "dimensionless",
    "terminal_tau_call_over_strike": "dimensionless",
}


def config_for(g, o):
    return HestonConfig(**g, **o)


def geometry(c, r):
    x = r["x"]
    v = r["v"]
    p = np.vstack(
        (
            np.column_stack((x, np.zeros(len(x)))),
            np.column_stack((x, np.full(len(x), c.v_max))),
            np.column_stack((np.full(len(v), c.x_min), v)),
            np.column_stack((np.full(len(v), c.x_max), v)),
        )
    )
    n = np.vstack(
        (
            np.tile([0.0, -1.0], (len(x), 1)),
            np.tile([0.0, 1.0], (len(x), 1)),
            np.tile([-1.0, 0.0], (len(v), 1)),
            np.tile([1.0, 0.0], (len(v), 1)),
        )
    )
    return np.column_stack((p, np.zeros(len(p)))), np.column_stack((n, np.zeros(len(n))))


def targets(c, r):
    ix = np.unique(np.linspace(0, c.nx, min(c.nx + 1, 41), dtype=int))
    iv = np.unique(np.linspace(0, c.nv, min(c.nv + 1, 21), dtype=int))
    x, v = np.meshgrid(r["x"][ix], r["v"][iv], indexing="ij")
    q = np.column_stack((x.ravel(), v.ravel(), np.zeros(x.size)))
    y = np.column_stack(
        (r["value"][c.steps // 2][np.ix_(ix, iv)].ravel(), r["value"][-1][np.ix_(ix, iv)].ravel())
    )
    return q, y


def native_check(d):
    if max(d[k] for k in ("weak_step_max", "boundary_max")) > 1e-8:
        raise ValueError("Native academic PDE recurrence/boundary mismatch")
    if (
        max(d["lower_bound_violation"], d["upper_bound_violation"]) > 0.002
        or d["interior_l2"] > 0.05
        or d["quadrature_difference"] > 1e-5
    ):
        raise ValueError(f"Native academic synthetic benchmark screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    x, n = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        x_axis=r["x"],
        variance_axis=r["v"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native correlated log-coordinate Crank–Nicolson/Rannacher finite difference, one-sided drift where centered axial rates negative",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Only synthetic academic European call normalized PDE. No market data, investment advice or transactions. Degenerate v=0 drift, reflecting upper variance ghost, explicit truncated asymptotic Dirichlet x sides unlike legacy upper S derivative. Mixed derivative centered; no unconditional positivity claim. Feller-satisfied parameter domain.",
                "representation": "Raw all x,v,tau numerical values and Rannacher intermediate; deterministic 41x21 subsample up to grid size at mid/final tau only, geometry grouping means mathematical coefficient/domain groups. Generic *_m keys are mathematical coordinates x and variance, not physical geometry.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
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
            raise ValueError("Native academic Heston data/archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, predicted, target):
    p = np.asarray(predicted)
    q = np.asarray(q)
    if p.shape != (len(q), 2) or not np.all(np.isfinite(p)):
        raise ValueError("Finite learned academic snapshots required")
    t = np.array([c.steps // 2 / c.steps * c.maturity, c.maturity])
    S = np.exp(q[:, 0])[:, None]
    low = np.maximum(S - np.exp(-c.r * t), 0)
    high = S
    mask = (abs(q[:, 0]) <= 0.5) & (q[:, 1] >= 0.02) & (q[:, 1] <= 0.14)
    return {
        "lower_bound_violation": float(max(0.0, np.max(low - p))),
        "upper_bound_violation": float(max(0.0, np.max(p - high))),
        "time_order_violation": float(max(0.0, np.max(p[:, 0] - p[:, 1]))),
        "interior_l2": float(
            np.linalg.norm(p[mask] - target[mask]) / max(np.linalg.norm(target[mask]), 1e-30)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic normalized synthetic correlated Heston PDE",
        domain="academic mathematical PDE only",
        fields=FIELDS,
        field_scale=(1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"kappa": (1.5, 2.3), "theta": (0.035, 0.055), "v_max": (0.4, 0.56)},
        operating_params={
            "sigma_v": (0.20, 0.30),
            "rho": (-0.65, -0.30),
            "r": (0.01, 0.04),
            "maturity": (0.5, 1.0),
        },
        reference={
            "name": "Native 2D correlated finite difference and independent characteristic inversion",
            "implements": "solver",
            "provenance": "Synthetic mathematical coefficients only, no market data or advice. Groups denote coefficient/truncation domain not physical geometry.",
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
    c = HestonConfig()
    configurations = {}
    for n in (1, 2, 4):
        configurations[f"space_{n}"] = replace(c, nx=40 * n, nv=20 * n, steps=240)
        configurations[f"deterministic_{n}"] = replace(
            c, sigma_v=0.0, rho=0.0, nx=40 * n, nv=20 * n, steps=240
        )
    for n in (60, 120, 240, 480):
        configurations[f"time_{n}"] = replace(c, steps=n)
    configurations["wider"] = replace(
        c, x_min=-4.0, x_max=3.0, v_max=0.72, nx=112, nv=60, steps=240
    )
    result = {}
    for label, conf in configurations.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        result[label] = d
    data = {
        "resolutions": result,
        "domain_atm_relative": abs(
            result["wider"]["terminal_atm"] - result["space_2"]["terminal_atm"]
        )
        / max(abs(result["wider"]["terminal_atm"]), 1e-30),
        "scope": "Independent characteristic quadrature in correlated synthetic case; deterministic integrated variance analytic limit; space/time/domain separate. Failed native screens retained.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
