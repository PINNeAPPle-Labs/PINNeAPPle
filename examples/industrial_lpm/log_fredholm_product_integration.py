"""Academic logarithmic Fredholm product-integration LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.log_fredholm_product_integration import (
    LogFredholmConfig,
    audit,
    learned_residual,
    solve,
)

CASE_NAME = "log_fredholm_product_integration"
FIELDS = {"scalar": "dimensionless"}


def config_for(g, o):
    return LogFredholmConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    p = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
    n = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    n[0] = [-1.0, 0.0, 0.0]
    n[-1] = [1.0, 0.0, 0.0]
    return p, n


def targets(r):
    x = r["query"]
    return np.column_stack((x, np.zeros(len(x)), np.zeros(len(x)))), r["field"][:, None]


def native_check(c, d):
    if (
        max(
            d[k]
            for k in (
                "linear_system_relative",
                "constant_moment_max",
                "linear_moment_max",
                "independent_source_max",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Log product-integration linear/moment check failed: {d}")
    limit = 1e-8 if c.curvature == 0 else 1e-3
    if (
        max(d["exact_relative_l2"], d["independent_residual_relative"]) > limit
        or d["condition"] > 1e4
    ):
        raise ValueError(f"Log product-integration approximation screen failed: {d}")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    x, n = geometry(c)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        quadrature_nodes=r["nodes"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native exact-cell P1 product-integration logarithmic collocation",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Academic log|x-s| kernel with exact analytic self-cell and endpoint integration, actual varied dimensionless interval [0,L]. Legacy L=1 linear manufactured solution unchanged; nontrivial quadratic extension. Finite-system condition, not continuous operator spectral certification.",
                "representation": "Raw nodal collocation, full exact cell-integrated coefficient matrix, nodal solutions, 129 P1 query values; dimensionless *_m keys are numerical interface names, not physical geometry.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if screen:
        native_check(c, d)
    return x, n, q, y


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
            raise ValueError("Log Fredholm native target archive mismatch")
        d = audit(c, r)
        if screen:
            native_check(c, d)
        return d


def predicted_ledger(c, q, predicted):
    if np.asarray(predicted).shape != (129, 1):
        raise ValueError("Complete finite learned scalar required")
    return {
        "independent_log_residual": learned_residual(
            c, np.asarray(q)[:, 0], np.asarray(predicted)[:, 0]
        )
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic weakly singular logarithmic Fredholm product integration",
        domain="abstract mathematical integral equation",
        fields=FIELDS,
        field_scale=(2.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.8, 1.18), "a": (0.8, 1.3), "b": (0.18, 0.75)},
        operating_params={"lam": (0.1, 0.7), "curvature": (0.03, 0.28)},
        reference={
            "name": "Native P1 singular product-integration and independent adaptive logarithmic quadrature",
            "implements": "solver",
            "provenance": "Varying true mathematical intervals; no CAD or physical geometry.",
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
    c = LogFredholmConfig(a=1.1, b=0.6, curvature=0.3, lam=0.6)
    cases = {}
    for n in (4, 8, 16, 32, 64):
        cases[f"linear_{n}"] = replace(c, cells=n, curvature=0.0)
        cases[f"quadratic_{n}"] = replace(c, cells=n)
    cases["legacy"] = LogFredholmConfig()
    cases["extended"] = replace(c, length=1.18)
    for i, lam in enumerate((-0.45, 0.0, 0.4, 0.85)):
        cases[f"condition_{i}"] = replace(c, lam=lam)
    results = {}
    for label, conf in cases.items():
        try:
            _, _, q, y = simulate_native({}, {}, folder / label, config=conf, screen=False)
        except ValueError as exc:
            results[label] = {
                "configuration": asdict(conf),
                "native_screen": "REJECT",
                "screen_reason": str(exc),
            }
            continue
        d = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf, screen=False
        )
        try:
            native_check(conf, d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
    data = {
        "resolutions": results,
        "observed_order": float(
            np.log2(
                results["quadratic_32"]["exact_relative_l2"]
                / results["quadratic_64"]["exact_relative_l2"]
            )
        ),
        "scope": "Exact linear representability plus quadratic nontrivial order, independent weighted log quadrature and finite-system conditioning. Coarse and failed checks retained.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
