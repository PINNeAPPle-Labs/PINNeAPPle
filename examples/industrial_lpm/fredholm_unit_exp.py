"""Academic Fredholm constant-kernel exponential Nyström LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.fredholm_unit_exp import (
    FredholmConfig,
    audit,
    learned_residual,
    solve,
)

CASE_NAME = "fredholm_unit_exp"
FIELDS = {"scalar": "dimensionless"}


def config_for(g, o):
    return FredholmConfig(**g, **o)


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


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "discrete_residual_relative",
                "condition_formula_relative",
                "quadrature_weight_error",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native Nyström linear consistency failed: {d}")
    if max(d["continuous_condition"], d["discrete_condition"]) > 1e4:
        raise ValueError("Fredholm condition screen failed")
    if max(d[k] for k in ("continuous_residual_relative", "exact_relative_l2")) > 1e-8:
        raise ValueError("Fredholm quadrature/analytical accuracy screen failed")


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
        quadrature_nodes=r["nodes"],
        quadrature_weights=r["weights"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native quadrature-weighted symmetric Nyström linear solve of constant-kernel second-kind Fredholm",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Academic interval x in [0,L], exact legacy L=1, e^x case at amplitude=exponent=1 and zero source perturbation; separate generalized exponential and source perturbation. Continuous singular lambda=1/L rejected; near ill-conditioned screen before discretization, independent of rule.",
                "representation": "Dimensionless 1D query with two zero display coordinates (generic *_m names only); auxiliary interval sample normals for generic point operator, not physical geometry. Raw nodes, weights, full matrix, solution, moment, 129 native reconstructed values.",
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
            raise ValueError("Native constant-kernel archive data mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, predicted):
    if np.asarray(predicted).shape != (129, 1):
        raise ValueError("Complete native scalar query required")
    return {
        "independent_integral_residual": learned_residual(
            c, np.asarray(q)[:, 0], np.asarray(predicted)[:, 0]
        ),
        "constant_shift_relative": float(
            np.max(
                np.abs(
                    (predicted[:, 0] - c.amplitude * np.exp(c.exponent * np.asarray(q)[:, 0]))
                    - (predicted[0, 0] - c.amplitude)
                )
            )
            / max(np.linalg.norm(predicted[:, 0]) / np.sqrt(129), 1e-30)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic constant-kernel Fredholm exponential Nyström integral",
        domain="abstract mathematical integral equation",
        fields=FIELDS,
        field_scale=(3.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.85, 1.12), "amplitude": (0.8, 1.3), "exponent": (0.65, 1.35)},
        operating_params={"lam": (-1.4, 0.65), "perturbation": (-0.08, 0.08)},
        reference={
            "name": "Native weighted Nyström system and independent analytic constant-kernel solution",
            "implements": "solver",
            "provenance": "Pure mathematical coefficient groups with actual varying interval length; no physical geometry.",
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
    c = FredholmConfig(amplitude=1.2, exponent=1.3, lam=0.75, perturbation=0.07)
    cases = {"legacy": FredholmConfig(), "extended_interval": replace(c, length=1.1, lam=0.65)}
    for rule, orders in (
        ("gauss", (2, 4, 8, 12)),
        ("midpoint", (8, 16, 32, 64)),
        ("trapezoid", (8, 16, 32, 64)),
    ):
        for order in orders:
            cases[f"{rule}_{order}"] = replace(c, rule=rule, order=order)
    for idx, lam in enumerate((0.9, 0.99, 0.999, 0.99999, 1.0, 1.01)):
        cases[f"condition_{idx}"] = replace(c, lam=lam, perturbation=0.003)
    # Trapezoid might shift the discrete singularity; continuous singular
    # rejection must occur for every quadrature rule.
    cases["singular_trapezoid"] = replace(c, lam=1.0, rule="trapezoid", order=8)
    cases["singular_extended"] = replace(c, length=1.1, lam=1 / 1.1)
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
            native_check(d)
            d["native_screen"] = "PASS"
        except ValueError as exc:
            d["native_screen"] = "REJECT"
            d["screen_reason"] = str(exc)
        results[label] = d
    d = {
        "resolutions": results,
        "midpoint_observed_order": float(
            np.log2(
                results["midpoint_32"]["exact_relative_l2"]
                / results["midpoint_64"]["exact_relative_l2"]
            )
        ),
        "trapezoid_observed_order": float(
            np.log2(
                results["trapezoid_32"]["exact_relative_l2"]
                / results["trapezoid_64"]["exact_relative_l2"]
            )
        ),
        "scope": "Separate mathematical quadrature accuracy/conditioning study. Coarse rule and near-singular rejections retained, never used to select locked model.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
