"""Academic causal Volterra unit-kernel reference and grouped LPM campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.volterra_unit_exp import (
    VolterraConfig,
    audit,
    learned_residual,
    solve,
)

CASE_NAME = "volterra_unit_exp"
FIELDS = {"scalar": "dimensionless"}


def config_for(g, o):
    return VolterraConfig(**g, **o)


def geometry(c):
    # Actual mathematical interval, generic three-coordinate display embedding.
    x = np.linspace(0, c.length, 17)
    p = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
    n = np.tile([0.0, 1.0, 0.0], (len(x), 1))
    n[0] = [-1, 0, 0]
    n[-1] = [1, 0, 0]
    return p, n


def targets(r):
    x = r["query"]
    return np.column_stack((x, np.zeros(len(x)), np.zeros(len(x)))), r["field"][:, None]


def native_check(d):
    if (
        max(
            d[k]
            for k in ("native_residual_relative", "prefix_ledger_relative", "initial_value_error")
        )
        > 1e-10
    ):
        raise ValueError(f"Causal ledger invalid: {d}")
    if max(d[k] for k in ("independent_simpson_relative", "exact_relative_l2")) > 1e-4:
        raise ValueError(f"Causal reference accuracy screen failed: {d}")
    if d["minimum_local_pivot"] <= 0:
        raise ValueError("Nonpositive quadrature pivot")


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
        nodes=r["nodes"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Causal composite trapezoid second-kind Volterra Nyström march",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Dimensionless mathematical interval [0,L] with exponential manufactured source and optional delayed continuous ramp at L/2. Legacy exact case L=amplitude=exponent=lambda=1, perturbation=0. No physical geometry.",
                "representation": "Actual interval samples with y=z=0 visualization; generic *_m storage names only. Native nodes, source, causal prefix integrals and solution, interpolated query.",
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
            raise ValueError("Native causal archive data mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, predicted):
    if np.asarray(predicted).shape != (129, 1):
        raise ValueError("Complete native scalar query required")
    return learned_residual(c, np.asarray(q)[:, 0], np.asarray(predicted)[:, 0])


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic causal Volterra exponential Nyström integral",
        domain="abstract mathematical integral equation",
        fields=FIELDS,
        field_scale=(3.0,),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"length": (0.85, 1.12), "amplitude": (0.8, 1.3), "exponent": (0.65, 1.35)},
        operating_params={"lam": (-1.4, 1.8), "perturbation": (-0.15, 0.15)},
        reference={
            "name": "Native causal trapezoid Nyström march and independent analytic delayed ramp solution",
            "implements": "solver",
            "provenance": "Pure mathematical parameters and actual domain intervals; no physical geometry.",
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
    c = VolterraConfig(length=1.1, amplitude=1.2, exponent=1.35, lam=1.6, perturbation=0.1)
    cases = {
        "legacy": VolterraConfig(),
        "zero_lambda": replace(c, lam=0),
        "negative_lambda": replace(c, lam=-1.5),
    }
    cases.update({f"panels_{n}": replace(c, panels=n) for n in (8, 16, 32, 64, 128, 256, 512)})
    cases["delayed_ramp_off"] = replace(c, perturbation=0)
    cases["delayed_ramp_on"] = c
    results = {}
    for label, conf in cases.items():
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
        results[label] = d
    a = solve(c)
    b = solve(replace(c, perturbation=0))
    mid = c.panels // 2
    d = {
        "resolutions": results,
        "observed_order": float(
            np.log2(
                results["panels_256"]["exact_relative_l2"]
                / results["panels_512"]["exact_relative_l2"]
            )
        ),
        "causal_prefix_max_difference": float(
            np.max(abs(a["nodal_solution"][: mid + 1] - b["nodal_solution"][: mid + 1]))
        ),
        "post_event_max_difference": float(
            np.max(abs(a["nodal_solution"][mid + 1 :] - b["nodal_solution"][mid + 1 :]))
        ),
        "scope": "Native separate mesh study and delayed-source causality test; no locked-model selection.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
