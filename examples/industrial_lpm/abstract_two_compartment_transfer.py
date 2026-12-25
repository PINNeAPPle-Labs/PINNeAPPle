"""Dimensionless abstract two-state exchange and cumulative sink LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.abstract_two_compartment_transfer import (
    TransferConfig,
    audit,
    diagnostics,
    solve,
)

CASE_NAME = "abstract_two_compartment_transfer"
FIELDS = {"state_a": "1", "state_b": "1", "sink": "1"}


def config_for(g, o):
    return TransferConfig(**g, **o)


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
                "total_mass_abs_error",
                "initial_abs_error",
                "negative_violation",
                "upper_violation",
                "sink_decrease_violation",
                "live_increase_violation",
            )
        )
        > 1e-10
    ):
        raise ValueError(f"Native mathematical exchange balance failed: {d}")
    if (
        max(
            d["matrix_exponential_relative_l2"],
            d.get("one_state_exact_max_abs_error", 0),
            d.get("closed_exchange_exact_max_abs_error", 0),
            d.get("zero_sink_abs_error", 0),
        )
        > 1e-6
    ):
        raise ValueError(f"Native matrix exponential accuracy failed: {d}")
    if d["integrated_ode_max_abs_error"] > 1e-5:
        raise ValueError("Independent integrated equations failed")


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
                "solver": "Native fixed-step RK4 of dimensionless exchange plus cumulative sink",
                "scope": "Pure synthetic mathematical two-state transfer and sink, normalized initial total one. No dimensional conversion, drug identities, doses, clinical interpretation or human data. Independent augmented matrix exponential and integrated identities.",
                "representation": "Mathematical time interval, dimensionless; y=z=0 display only.",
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
        r = {k: a[k] for k in ("time", "states")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("Archived mathematical exchange target mismatch")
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
        title="Abstract dimensionless two-state exchange and sink",
        domain="pure mathematical linear ODE",
        fields=FIELDS,
        field_scale=(1.0, 1.0, 1.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"duration": (2.0, 4.0)},
        operating_params={
            "k_ab": (0.3, 0.9),
            "k_ba": (0.2, 0.7),
            "k_sink": (0.1, 0.5),
            "initial_a": (0.6, 0.95),
        },
        reference={
            "name": "Native RK4 and independent matrix exponential",
            "implements": "solver",
            "provenance": "Pure dimensionless mathematical populations only; no clinical or physical interpretation.",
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
    c = TransferConfig()
    cases = {f"steps_{n}": replace(c, steps=n) for n in (4, 8, 16, 32, 64, 128, 256)}
    cases["closed_exchange"] = replace(c, k_sink=0)
    cases["one_state"] = replace(c, k_ab=0, k_ba=0)
    cases["zero_rates"] = replace(c, k_ab=0, k_ba=0, k_sink=0)
    cases["forward_only"] = replace(c, k_ba=0)
    cases["higher_sink"] = replace(c, k_sink=0.5)
    cases["lower_sink"] = replace(c, k_sink=0.1)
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
                    results[f"steps_{n}"]["matrix_exponential_relative_l2"]
                    / results[f"steps_{2 * n}"]["matrix_exponential_relative_l2"]
                )
            )
            for n in (4, 8, 16, 32, 64, 128)
        ],
        "scope": "Independent exact mathematical matrix exponential and transfer/sink limiting cases; no dimensional or clinical interpretation.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
