"""Grouped pure mathematical bounded Riemann conservation-law benchmark."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_riemann_conservation import (
    RiemannConfig,
    audit,
    diagnostics,
    initial,
    solve,
)

CASE_NAME = "academic_riemann_conservation"
FIELDS = {"density": "dimensionless", "momentum": "dimensionless", "energy": "dimensionless"}
ALIASES = ("pde:sod_shock_tube_astro",)
LIMITS = {
    "exact_relative_l1": 0.08,
    "mass_balance": 1e-10,
    "momentum_balance": 1e-10,
    "energy_balance": 1e-10,
    "step_balance": 1e-10,
    "prescribed_boundary_relative": 1e-5,
    "positivity_violation": 1e-12,
    "nonpositive_fraction": 0.0,
}


def config_for(g, o):
    return RiemannConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 33)
    p = np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))])
    normals = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    normals[0] = [-1, 0, 0]
    normals[-1] = [1, 0, 0]
    return p, normals


def targets(r):
    x = (r["edges"][:-1] + r["edges"][1:]) / 2
    return np.column_stack([x, np.zeros(len(x)), np.zeros(len(x))]), r["history"][-1]


def native_check(d):
    for key, limit in LIMITS.items():
        if d[key] > limit:
            raise ValueError(f"Native mathematical Riemann {key}={d[key]} exceeds {limit}")
    if min(d["min_density"], d["min_pressure"]) <= 0:
        raise ValueError("Nonadmissible mathematical profile")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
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
        nodes_dimensionless=r["edges"],
        segments=np.column_stack([np.arange(c.n), np.arange(1, c.n + 1)]),
    )
    (folder / "solver_input.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    (folder / "solver.log").write_text(
        "Bounded dimensionless academic conservation-law FV\n"
        + json.dumps(d, indent=2, allow_nan=False)
        + "\n"
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            dict(
                solver="Native first-order local Lax-Friedrichs FV, adaptive explicit time, unclipped conservative variables",
                configuration=asdict(c),
                diagnostics=d,
                scope="Textbook dimensionless bounded one-dimensional mathematical conservation-law profile only, fixed synthetic initial and boundary states before end interactions. No actual hardware, blasts, detonation, explosives, high pressure, propulsion or operational application. Legacy unchanged.",
                representation="Dimensionless coordinate interval, generic *_m names are display only; no apparatus or CAD.",
                licence="Apache-2.0",
                aliases=ALIASES,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(d)
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Native mathematical archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, pred):
    x, _, _, _ = initial(c)
    q2 = np.column_stack([(x[:-1] + x[1:]) / 2, np.zeros(c.n), np.zeros(c.n)])
    if np.asarray(pred).shape != (c.n, 3) or not np.allclose(q, q2, rtol=1e-6, atol=1e-8):
        raise ValueError("Complete normalized mathematical cell field required")
    return diagnostics(c, np.asarray(pred, float))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Bounded mathematical conservation-law Riemann profile",
        domain="pure normalized textbook 1D hyperbolic conservation laws",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 2.5),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.95, 1.25), "split": (0.45, 0.55)},
        operating_params={
            "right_density": (0.125, 0.4),
            "right_pressure": (0.1, 0.35),
            "gamma": (1.3, 1.55),
            "end": (0.08, 0.14),
        },
        reference={
            "name": "Native conservative educational FV",
            "implements": "solver",
            "provenance": "Synthetic academic 1D final profile, independent unchanged exact Sod solution, no actual apparatus or operational physics.",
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
    c = RiemannConfig()
    cases = {f"space_{n}": replace(c, n=n) for n in (32, 64, 128, 256, 512)}
    cases.update({f"time_{s}": replace(c, n=256, cfl=s) for s in (0.4, 0.2, 0.1)})
    cases.update(
        {
            "uniform": replace(c, right_density=1.0, right_pressure=1.0),
            "stationary_contact": replace(c, right_pressure=1.0, right_density=0.5),
            "vary_domain": replace(c, length=1.2, split=0.45, end=0.12),
        }
    )
    res = {}
    for name, conf in cases.items():
        _, _, q, y = simulate_native({}, {}, folder / name, config=conf, screen=False)
        d = audit_native(
            folder / name / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as e:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(e)
        res[name] = d
    order = [
        float(
            np.log2(
                res[f"space_{n}"]["exact_relative_l1"] / res[f"space_{2 * n}"]["exact_relative_l1"]
            )
        )
        for n in (32, 64, 128, 256)
    ]
    t0 = np.load(folder / "time_0.4" / "native_fields.npz")["history"][-1]
    t1 = np.load(folder / "time_0.2" / "native_fields.npz")["history"][-1]
    t2 = np.load(folder / "time_0.1" / "native_fields.npz")["history"][-1]
    change = [
        float(np.linalg.norm(t0 - t1) / np.linalg.norm(t1)),
        float(np.linalg.norm(t1 - t2) / np.linalg.norm(t2)),
    ]
    d = dict(
        cases=res,
        observed_spatial_orders=order,
        time_successive_relative_changes=change,
        scope="Mathematical final profiles only. Discontinuities reduce convergence order; pre-interaction domain, explicit conserved flux. Coarse failures retained.",
    )
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
