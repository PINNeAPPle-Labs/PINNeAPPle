"""Pure abstract three-state bilinear exchange mathematical LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_three_state_bilinear_exchange import (
    ExchangeConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "abstract_three_state_bilinear_exchange"
FIELDS = {"state_a": "1", "state_b": "1", "state_c": "1"}


def config_for(g, o):
    return ExchangeConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.duration, 17)
    p = np.column_stack((x, 0 * x, 0 * x))
    n = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    n[0] = [-1, 0, 0]
    n[-1] = [1, 0, 0]
    return p, n


def targets(r):
    x = r["time"]
    return np.column_stack((x, 0 * x, 0 * x)), r["states"]


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "mass_abs_error",
                "initial_abs_error",
                "negative_violation",
                "upper_violation",
                "a_increase_violation",
                "c_decrease_violation",
            )
        )
        > 1e-10
    ):
        raise ValueError(f"Native mathematical conservation failed: {d}")
    if (
        max(
            d["adaptive_relative_l2"],
            d.get("analytic_limit_abs_error", 0),
            d.get("stationary_abs_error", 0),
            d.get("log_identity_abs_error", 0),
        )
        > 1e-6
    ):
        raise ValueError(f"Independent mathematical ODE accuracy failed: {d}")
    if d["integrated_identity_abs_error"] > 1e-5:
        raise ValueError("Independent integral identities failed")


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
                "solver": "Native positivity-preserving SSPRK3 abstract bilinear exchange",
                "scope": "Pure synthetic dimensionless three-state mathematical system, no pathogen, disease, human data, transmission optimization, forecasts, clinical or public-health application. Legacy dimensional epidemic preset untouched and not validated.",
                "production_approved": False,
                "representation": "Dimensionless mathematical time interval; y=z=0 display only.",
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
        r = {k: a[k] for k in ("time", "states")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived abstract exchange target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    return diagnostics(c, np.linspace(0, c.duration, c.steps + 1), predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Abstract dimensionless three-state mathematical exchange",
        domain="pure mathematical nonlinear ODE",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"duration": (2.0, 4.0)},
        operating_params={
            "interaction": (0.4, 0.9),
            "conversion": (0.2, 0.5),
            "initial_a": (0.45, 0.65),
            "initial_b": (0.15, 0.3),
        },
        reference={
            "name": "Native SSPRK3 and independent DOP853/analytic controls",
            "implements": "solver",
            "provenance": "Pure synthetic dimensionless mathematical states only; no epidemiological or human application.",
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
    c = ExchangeConfig()
    cases = {f"steps_{n}": replace(c, steps=n) for n in (8, 16, 32, 64, 128, 256, 512)}
    cases["zero_interaction"] = replace(c, interaction=0)
    cases["zero_conversion"] = replace(c, conversion=0)
    cases["zero_coefficients"] = replace(c, interaction=0, conversion=0)
    cases["stationary"] = replace(c, initial_b=0)
    cases["short_interval"] = replace(c, duration=1.5)
    cases["long_interval"] = replace(c, duration=4.5, steps=512)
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
        "time_order": [
            float(
                np.log2(
                    results[f"steps_{n}"]["adaptive_relative_l2"]
                    / results[f"steps_{2 * n}"]["adaptive_relative_l2"]
                )
            )
            for n in (8, 16, 32, 64, 128, 256)
        ],
        "scope": "Pure synthetic mathematical limiting cases and time convergence, no disease interpretation or application.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
