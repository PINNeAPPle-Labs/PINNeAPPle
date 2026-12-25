"""European call/put mathematical PDE native LPM, no market data or advice."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.european_log_pde import (
    LIMITATIONS,
    EuropeanPDEConfig,
    analytical,
    audit,
    solve,
)

CASE_NAME = "european_log_price_call_put"
FIELDS = {
    "call_over_strike": "1",
    "put_over_strike": "1",
    "call_delta": "1",
    "put_delta": "1",
    "call_gamma_times_strike": "1",
    "put_gamma_times_strike": "1",
}


def config_for(g, o):
    return EuropeanPDEConfig(**g, **o)


def geometry(c):
    # Abstract numerical x=log(S/K), tau=remaining years plane. No CAD/real
    # physical geometry or units of metres, despite generic LPM array names.
    x = np.linspace(-c.half_log_width, c.half_log_width, 41)
    t = np.linspace(0, c.maturity_years, 26)
    a = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    b = np.c_[x, np.full_like(x, c.maturity_years), np.zeros_like(x)]
    left = np.c_[np.full_like(t, -c.half_log_width), t, np.zeros_like(t)]
    r = np.c_[np.full_like(t, c.half_log_width), t, np.zeros_like(t)]
    p = np.vstack([a, b, left, r])
    n = np.vstack(
        [
            np.tile([0, -1, 0], (len(a), 1)),
            np.tile([0, 1, 0], (len(b), 1)),
            np.tile([-1, 0, 0], (len(left), 1)),
            np.tile([1, 0, 0], (len(r), 1)),
        ]
    )
    verts = np.array(
        [
            [-c.half_log_width, 0, 0],
            [c.half_log_width, 0, 0],
            [c.half_log_width, c.maturity_years, 0],
            [-c.half_log_width, c.maturity_years, 0],
        ]
    )
    return p, n, verts, np.array([[0, 1, 2], [0, 2, 3]])


def targets(c, r):
    x, t = r["log_moneyness"], r["tau_years"]
    # Predeclared deterministic subset of numerical grid, all fields exact
    # actual discrete native values. Full grids/payoff/half-step are archived.
    i = np.unique(np.linspace(1, len(x) - 2, min(39, len(x) - 2), dtype=int))
    j = np.unique(np.linspace(1, len(t) - 1, min(25, len(t) - 1), dtype=int))
    xx, tt = np.meshgrid(x[i], t[j])
    q = np.column_stack([xx.ravel(), tt.ravel(), np.zeros(xx.size)])
    v = r["normalized_price"][np.ix_(j, i)]
    d = r["delta"][np.ix_(j - 1, i - 1)]
    gamma = r["gamma"][np.ix_(j - 1, i - 1)] * c.strike
    return q, np.concatenate([v, d, gamma], axis=2).reshape(-1, 6), i, j


def simulate_native(g, o, folder, *, config=None):
    c = config if config is not None else config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n, v, tr = geometry(c)
    q, y, i, j = targets(c, r)
    np.savez_compressed(
        folder / "native_fields.npz", **r, query_m=q, target=y, query_x_index=i, query_t_index=j
    )
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        vertices_m=v,
        surface_triangles=tr,
        groups=np.zeros(len(p), int),
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native constant-coefficient log-coordinate CN/Rannacher banded FD",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": LIMITATIONS,
                "production_approved": False,
                "query_semantics": "Mathematical log-moneyness x, years remaining tau, planar z=0. Not 3D geometry, not metres. Price scaled by strike, delta dimensionless, gamma multiplied by strike. At most 39×25 positive-time interior actual grid nodes; full raw field archived.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return p, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config if config is not None else config_for(g, o)
    with np.load(path, allow_pickle=False) as a:
        r = {
            k: a[k]
            for k in a.files
            if k not in ("query_m", "target", "query_x_index", "query_t_index")
        }
        q2, y, i, j = targets(c, r)
        if not (
            np.array_equal(a["query_m"], q2)
            and np.array_equal(a["target"], y)
            and np.array_equal(a["query_x_index"], i)
            and np.array_equal(a["query_t_index"], j)
        ):
            raise ValueError("native log PDE query/target mismatch")
        if not np.allclose(q, q2, rtol=1e-6, atol=1e-8) or not np.allclose(
            target, y, rtol=1e-6, atol=1e-8
        ):
            raise ValueError("native dataset mismatch")
        return audit(c, r)


def prediction_gates(c, q, p):
    x, t = q[:, 0], q[:, 1]
    asset = np.exp(x - c.dividend_yield * t)
    discount = np.exp(-c.rate * t)
    parity = asset - discount
    lower = np.column_stack([np.maximum(parity, 0.0), np.maximum(-parity, 0.0)])
    upper = np.column_stack([asset, discount])
    dc = np.exp(-c.dividend_yield * t)
    return {
        "parity_max_normalized": float(np.max(abs(p[:, 0] - p[:, 1] - parity))),
        "price_bound_violation": float(
            max(0.0, (lower - p[:, :2]).max(), (p[:, :2] - upper).max())
        ),
        "delta_parity_max": float(np.max(abs(p[:, 2] - p[:, 3] - dc))),
        "delta_bound_violation": float(
            max(0.0, -p[:, 2].min(), (p[:, 2] - dc).max(), p[:, 3].max(), (-dc - p[:, 3]).max())
        ),
        "gamma_parity_max": float(np.max(abs(p[:, 4] - p[:, 5]))),
        "negative_gamma_scaled": float(max(0.0, -p[:, 4:].min())),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="European mathematical call-put PDE, planar log-price/time domain",
        domain="mathematical PDE verification only",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 1.0, 1.0, 3.0, 3.0),
        characteristic_length_m=1.0,
        tolerance=0.10,
        geometry_params={
            "strike": (75.0, 125.0),
            "maturity_years": (0.65, 1.4),
            "half_log_width": (2.4, 2.8),
        },
        operating_params={
            "volatility": (0.18, 0.38),
            "rate": (-0.015, 0.065),
            "dividend_yield": (0.0, 0.045),
        },
        reference={
            "name": "Native log-grid Crank-Nicolson/Rannacher and independent European analytic solution",
            "implements": "solver",
            "provenance": LIMITATIONS,
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = EuropeanPDEConfig(half_log_width=2.4)
    results = {}
    for family, configs in (
        ("space", [replace(c, nx=n, nt=640) for n in (81, 161, 321)]),
        ("time", [replace(c, nx=321, nt=n) for n in (40, 80, 160)]),
        (
            "domain",
            [
                replace(c, half_log_width=w, nx=n, nt=160)
                for w, n in ((0.9, 61), (1.8, 121), (2.7, 181))
            ],
        ),
    ):
        results[family] = {}
        for label, conf in zip(("coarse", "medium", "fine"), configs, strict=True):
            path = folder / (family + "_" + label)
            _, _, q, y = simulate_native({}, {}, path, config=conf)
            results[family][label] = audit_native(
                path / "native_fields.npz", {}, {}, q, y, config=conf
            )
    # Same physical (log-price, remaining-time) nodes on every resolution:
    # no interpolation and no artificial temporal convergence inferred from
    # a space-dominated analytic error. Compare pairwise field differences.
    sensitivity = {}
    for family, step in (("space", 0.06), ("time", 0.015), ("domain", 0.03)):
        common_x = np.arange(-round(0.6 / step), round(0.6 / step) + 1) * step
        vals = {}
        for level in ("coarse", "medium", "fine"):
            with np.load(
                folder / (family + "_" + level) / "native_fields.npz", allow_pickle=False
            ) as a:
                x = a["log_moneyness"]
                t = a["tau_years"]
                i = np.argmin(abs(x[:, None] - common_x[None, :]), axis=0)
                j = np.argmin(abs(t[:, None] - np.array([0.25, 0.5, 0.75, 1.0])[None, :]), axis=0)
                if not np.allclose(x[i], common_x, atol=1e-10, rtol=0) or not np.allclose(
                    t[j], [0.25, 0.5, 0.75, 1.0], atol=1e-10, rtol=0
                ):
                    raise ValueError("nonmatching convergence support")
                vals[level] = np.concatenate(
                    [
                        a["normalized_price"][np.ix_(j, i)],
                        a["delta"][np.ix_(j - 1, i - 1)],
                        a["gamma"][np.ix_(j - 1, i - 1)] * c.strike,
                    ],
                    axis=2,
                )
        sensitivity[family] = {}
        for a, b in (("coarse", "medium"), ("medium", "fine")):
            compare = {}
            for name, sl in (
                ("price", slice(0, 2)),
                ("delta", slice(2, 4)),
                ("gamma", slice(4, 6)),
            ):
                difference = float(
                    np.linalg.norm(vals[a][:, :, sl] - vals[b][:, :, sl])
                    / max(np.linalg.norm(vals[b][:, :, sl]), 1e-30)
                )
                compare[name] = {
                    "relative_change": difference,
                    "threshold": 0.03,
                    "passed": difference <= 0.03,
                }
            sensitivity[family][a + "_to_" + b] = compare
    # Direct legacy call numerical comparison on overlap. Legacy result has
    # different S mesh/finite endpoint; report errors independently vs exact.
    from pinneapple_physics.pde_environment.presets import get_preset
    from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

    conf = replace(c, dividend_yield=0.0)
    spec = get_preset(
        "black_scholes_1d", sigma=conf.volatility, r=conf.rate, K=conf.strike, T=conf.maturity_years
    )
    out = FDMSolver(nx=241, nt=240).solve_from_spec(spec)
    ss = out.extras["coords"]["S"]
    mask = (ss >= 0.5 * conf.strike) & (ss <= 2 * conf.strike)
    exact = analytical(conf, np.log(ss[mask] / conf.strike), conf.maturity_years)[:, 0]
    legacy = np.asarray(out.result)[mask, -1]
    rr = solve(conf)
    numerical = np.interp(
        np.log(ss[mask] / conf.strike),
        rr["log_moneyness"],
        rr["normalized_price"][-1, :, 0] * conf.strike,
    )
    comparison = {
        "legacy_call_relative_l2": float(np.linalg.norm(legacy - exact) / np.linalg.norm(exact)),
        "separate_log_call_relative_l2": float(
            np.linalg.norm(numerical - exact) / np.linalg.norm(exact)
        ),
        "cross_grid_call_relative_l2": float(
            np.linalg.norm(numerical - legacy) / np.linalg.norm(exact)
        ),
    }
    np.savez_compressed(
        folder / "legacy_call_overlap.npz",
        S=ss[mask],
        legacy=legacy,
        log_reference=numerical,
        exact=exact,
    )
    result = {
        "resolutions": results,
        "sensitivity": sensitivity,
        "legacy_comparison": comparison,
        "scope": LIMITATIONS,
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
