"""Dimensionless Lane–Emden interior LPM and separate first-zero study."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.academic_lane_emden import (
    LaneEmdenConfig,
    audit,
    learned_diagnostics,
    solve,
)

CASE_NAME = "academic_lane_emden"
FIELDS = {"theta": "dimensionless", "phi": "dimensionless", "mass_integral": "dimensionless"}


def config_for(g, o):
    return LaneEmdenConfig(**g, **o)


def geometry(c):
    x = np.linspace(0, c.radius, 17)
    p = np.column_stack((x, np.zeros(len(x)), np.zeros(len(x))))
    normals = np.tile([0.0, 1.0, 0.0], (len(p), 1))
    normals[0] = [-1, 0, 0]
    normals[-1] = [1, 0, 0]
    return p, normals


def targets(r):
    x = r["query"]
    return np.column_stack((x, np.zeros(len(x)), np.zeros(len(x)))), r["field"]


def native_check(d):
    if d["first_zero_detected"] != d["reference_first_zero_detected"]:
        raise ValueError("First zero disagrees with independent reference")
    if (
        max(d["adaptive_relative_l2"], d.get("closed_form_relative_l2", 0), d["first_zero_error"])
        > 5e-5
    ):
        raise ValueError(f"Native ODE/first zero accuracy failed: {d}")
    if max(d[k] for k in ("independent_mass_relative", "independent_theta_relative")) > 5e-4:
        raise ValueError(f"Independent integral screen failed: {d}")
    if d["center_error"] > 1e-12 or d["min_theta"] < -1e-12 or d["max_theta_increase"] > 1e-12:
        raise ValueError("Centre, positivity, or monotonicity check failed")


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
        folder / "geometry.npz", points_m=p, normals=n, groups=np.zeros(len(p), int)
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Dimensionless regular-centre RK4 with mass-integral variable and first-zero Hermite event",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Pure mathematical radial ODE; no dimensional stellar/engineering calculation. Independent adaptive DOP853 and analytical n=0,1,5. Exterior not simulated. Interior campaign domain prescribed before solve, not event-dependent geometry.",
                "representation": "Dimensionless radial interval with y=z=0 visualization embedding. Native integration nodes, theta/mass, derivatives, event state and 129 query values; generic *_m names only.",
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
            raise ValueError("Archived Lane–Emden data mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, q, predicted):
    return learned_diagnostics(c, np.asarray(q)[:, 0], predicted)


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Academic dimensionless Lane–Emden regular centre",
        domain="mathematical polytropic ODE",
        fields=FIELDS,
        field_scale=(1.0, 0.4, 2.0),
        characteristic_length_m=1.0,
        tolerance=0.1,
        geometry_params={"radius": (1.3, 2.2)},
        operating_params={"n": (0.0, 5.0)},
        reference={
            "name": "Native regular-centre RK4 and independent DOP853/closed forms",
            "implements": "solver",
            "provenance": "Pure mathematical radial interval and index; no physical geometry or stellar parameters.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe native label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        if not np.isclose(q[-1, 0], spec.geometry["radius"], rtol=0, atol=1e-12):
            raise ValueError(
                "Campaign is interior-only, zero event cannot determine input geometry"
            )
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = LaneEmdenConfig(radius=2.1, n=1.5)
    cases = {f"panels_{n}": replace(c, panels=n) for n in (32, 64, 128, 256, 512)}
    for n in (0, 1, 5):
        cases[f"analytic_{n}"] = replace(c, n=n)
    for n in (0, 1, 1.5, 3, 5):
        cases[f"event_{n}"] = LaneEmdenConfig(radius=8, n=n, panels=1024)
    cases["event_n1_coarse"] = LaneEmdenConfig(radius=4, n=1, panels=32)
    cases["event_n1_short"] = LaneEmdenConfig(radius=3, n=1, panels=256)
    cases["event_n1_long"] = LaneEmdenConfig(radius=4, n=1, panels=512)
    cases["event_n1_longer"] = LaneEmdenConfig(radius=8, n=1, panels=1024)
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
    d = {
        "resolutions": results,
        "observed_orders": [
            float(
                np.log2(
                    results[f"panels_{n}"]["adaptive_relative_l2"]
                    / results[f"panels_{n * 2}"]["adaptive_relative_l2"]
                )
            )
            for n in (32, 64, 128, 256)
        ],
        "scope": "Separate mathematical mesh accuracy, root censoring and domain sensitivity; no locked-model selection.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
