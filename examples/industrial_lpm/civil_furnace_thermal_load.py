"""Civil stationary furnace prescribed thermal load campaign."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_furnace_thermal_load import (
    FurnaceThermalConfig,
    audit,
    solve,
)

CASE_NAME = "civil_furnace_thermal_load"
FIELDS = {"peak_temperature_rise_k": "K", "final_temperature_rise_k": "K"}


def config_for(g, o):
    return FurnaceThermalConfig(**g, **o)


def geometry(c, r):
    x = r["x_edges"]
    y = r["y_edges"]
    p = np.vstack(
        (
            np.column_stack((x, np.zeros(len(x)))),
            np.column_stack((x, np.full(len(x), c.height_m))),
            np.column_stack((np.zeros(len(y)), y)),
            np.column_stack((np.full(len(y), c.length_m), y)),
            np.column_stack((x, np.full(len(x), c.stock_fraction * c.height_m))),
        )
    )
    n = np.vstack(
        (
            np.tile([0.0, -1.0], (len(x), 1)),
            np.tile([0.0, 1.0], (len(x), 1)),
            np.tile([-1.0, 0.0], (len(y), 1)),
            np.tile([1.0, 0.0], (len(y), 1)),
            np.tile([0.0, 1.0], (len(x), 1)),
        )
    )
    return np.column_stack((p, np.zeros(len(p)))), np.column_stack((n, np.zeros(len(n))))


def targets(r):
    x = r["points"]
    u = r["temperature_k"]
    return np.column_stack((x, np.zeros(len(x)))), np.column_stack(
        (u.max(axis=0) - u[0], u[-1] - u[0])
    )


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "volume_flux_max",
                "energy_relative",
                "local_relative",
                "stock_energy_relative",
            )
        )
        > 1e-7
    ):
        raise ValueError(f"Stationary thermal ledger outside tolerance: {d}")
    if d["min_temperature_k"] < 540 or d["max_temperature_k"] > 1500:
        raise ValueError("Temperature outside declared illustrative sensible thermal range")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    x, n = geometry(c, r)
    q, y = targets(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        x_edges=r["x_edges"],
        y_edges=r["y_edges"],
        solid=r["solid"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "Native conservative FV 2D transient thermal sensible heat with implicit nonlinear effective gray exchange",
                "configuration": asdict(c),
                "diagnostics": d,
                "production_approved": False,
                "scope": "Stationary civil industrial thermal-load exercise; gas circulation prescribed and fixed, thermal power prescribed with on/off schedule, solid load conduction and effective local convective/gray thermal exchange. Low prescribed electrical heat domain selected before any generated split; initial higher-power preflight rejected and retained. No chemical combustion, resolved CFD, radiative transfer equation, burner, phase change, real furnace qualification or safety claim. Unit out-of-plane depth.",
                "representation": "Resolved gas and solid FV cell centers in metres, full native transient history, peak and final deviation from initial temperature in kelvin.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    native_check(d)
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query_m", "target")}
        q2, y = targets(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-5)
        ):
            raise ValueError("Native thermal archive mismatch")
        d = audit(c, r)
        native_check(d)
        return d


def predicted_ledger(predicted):
    p = np.asarray(predicted)
    if p.ndim != 2 or p.shape[1] != 2 or not np.all(np.isfinite(p)):
        raise ValueError("Finite peak/final temperature deviations required")
    return {
        "peak_negative_k": float(max(0.0, -p[:, 0].min())),
        "final_above_peak_k": float(max(0.0, np.max(p[:, 1] - p[:, 0]))),
        "absolute_temperature_violation_k": float(max(0.0, -650 - p[:, 1].min())),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Stationary civil industrial prescribed furnace heat and metal load",
        domain="industrial thermal processing",
        fields=FIELDS,
        field_scale=(150.0, 100.0),
        characteristic_length_m=3.0,
        tolerance=0.1,
        geometry_params={
            "length_m": (2.7, 3.3),
            "height_m": (1.45, 1.75),
            "stock_fraction": (0.15, 0.21),
        },
        operating_params={
            "heat_power_w": (6000.0, 12000.0),
            "circulation_m2_s": (0.08, 0.17),
            "interface_h": (22.0, 38.0),
            "duration_s": (420.0, 540.0),
        },
        reference={
            "name": "Native finite-volume prescribed thermal source and conservative gas/solid transient",
            "implements": "solver",
            "provenance": "Civil stationary process heat only, no reacting flow, burner, radiative transfer equation or process rating.",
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
    c = FurnaceThermalConfig()
    results = {}
    for label, n in (("coarse", 1), ("medium", 2), ("fine", 4)):
        conf = replace(c, nx=12 * n, stock_ny=3 * n, gas_ny=6 * n)
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    for n in (60, 120, 240, 480):
        conf = replace(c, steps=n)
        label = f"time_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    for n in (1, 2, 4):
        conf = replace(
            c,
            control="diffusion",
            heat_power_w=0,
            nx=12 * n,
            stock_ny=3 * n,
            gas_ny=6 * n,
            steps=120 * n * n,
        )
        label = f"diffusion_{n}"
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        results[label] = audit_native(
            folder / label / "native_fields.npz", {}, {}, q, y, config=conf
        )
    conf = replace(c, control="insulated", heat_power_w=1000.0)
    _, _, q, y = simulate_native({}, {}, folder / "insulated", config=conf)
    results["insulated"] = audit_native(
        folder / "insulated" / "native_fields.npz", {}, {}, q, y, config=conf
    )
    # Predeclared final mean / peak / cumulative heat sensitivity; deviations
    # relative to temperature rise instead of absolute Kelvin.
    gates = {}
    for prefix, a, b in (("space", "medium", "fine"), ("time", "time_240", "time_480")):
        for key in (
            "peak_gas_cell_k",
            "peak_gas_mean_k",
            "final_stock_mean_k",
            "net_wall_j",
            "stock_exchange_j",
        ):
            x, y = results[a][key], results[b][key]
            denom = max(abs(y - 650), 1.0) if key.endswith("_k") else max(abs(y), 1.0)
            e = abs(x - y) / denom
            gates[prefix + "_" + key] = {"relative": e, "limit": 0.05, "passed": e <= 0.05}
    data = {
        "resolutions": results,
        "sensitivity": gates,
        "scope": "Independent uniform diffusion cosine limit with zero normal flux; insulated prescribed source energy control; thermal sensitivity separate from train/locked.",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
