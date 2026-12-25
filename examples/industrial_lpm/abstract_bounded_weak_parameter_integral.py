"""Pure dimensionless bounded weak-parameter scalar quadrature LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_bounded_weak_parameter_integral import (
    IntegralConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "abstract_bounded_weak_parameter_integral"
FIELDS = {"integral": "1", "remainder": "1"}


def config_for(g, o):
    return IntegralConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.length, 17)
    p = np.column_stack((x, 0 * x, 0 * x))
    n = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    n[0] = [-1, 0, 0]
    n[-1] = [1, 0, 0]
    return p, n


def targets(r):
    x = r["x"]
    return np.column_stack((x, 0 * x, 0 * x)), np.column_stack((r["integral"], r["remainder"]))


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "initial_abs_scaled",
                "increment_negative_scaled",
                "remainder_identity_scaled",
                "remainder_lower_scaled",
                "remainder_upper_scaled",
            )
        )
        > 1e-9
    ):
        raise ValueError(f"Mathematical remainder bound failed: {d}")
    if d["integral_relative_l2"] > 1e-8 or d["independent_prefix_abs_scaled"] > 1e-6:
        raise ValueError(f"Independent scalar integral accuracy failed: {d}")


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
        folder / "geometry.npz", points_m=p, normals=n, groups=np.zeros(len(p), int)
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native composite midpoint Simpson quadrature, bounded mathematical scalar integrand",
                "scope": "Pure mathematical weak-parameter Taylor remainder and cumulative integral, no dimensional mapping, physical constants, rays, geodesics, deflection, aiming or operational quantities. Not a validation or alias of the legacy astrophysical case.",
                "production_approved": False,
                "representation": "Abstract dimensionless integration interval; y=z=0 display only.",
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
            for k in ("x", "edge_values", "mid_values", "increments", "integral", "remainder")
        }
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived scalar quadrature target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    return diagnostics(c, np.linspace(0, c.length, c.panels + 1), predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract bounded weak-parameter scalar integral",
        domain="pure mathematical quadrature",
        fields=FIELDS,
        field_scale=(1.0, 0.01),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.8, 1.3)},
        operating_params={"alpha": (0.08, 0.24), "amplitude": (0.6, 1.0)},
        reference={
            "name": "Native midpoint Simpson quadrature and independent analytic asinh/Taylor bound",
            "implements": "solver",
            "provenance": "Pure dimensionless bounded mathematical scalar; no physical conversion, ray or operational quantity.",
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
    c = IntegralConfig(length=1.3, alpha=0.24)
    cases = {f"panels_{n}": replace(c, panels=n) for n in (4, 8, 16, 32, 64, 128)}
    cases["zero_parameter"] = replace(c, alpha=0)
    cases["lower_parameter"] = replace(c, alpha=0.06)
    cases["higher_parameter"] = replace(c, alpha=0.3)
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
    d = {
        "resolutions": results,
        "quadrature_order": [
            float(
                np.log2(
                    results[f"panels_{n}"]["integral_relative_l2"]
                    / results[f"panels_{2 * n}"]["integral_relative_l2"]
                )
            )
            for n in (4, 8, 16, 32, 64)
        ],
        "scope": "Bounded abstract mathematical integral, separated from dimensional astrophysical legacy; no physical mapping.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
