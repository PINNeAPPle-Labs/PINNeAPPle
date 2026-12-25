"""Civil thickness-averaged electronic board transient grouped LPM."""

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.civil_pcb_transient_sheet import (
    BoardConfig,
    audit,
    solve,
    targets,
)

CASE_NAME = "civil_pcb_transient_sheet"
FIELDS = {
    "peak_temperature_rise_k": "K",
    "switch_temperature_rise_k": "K",
    "final_temperature_rise_k": "K",
}


def config_for(g, o):
    return BoardConfig(**g, **o)


def geometry(c):
    # Physical plate top/bottom corners and face grid; solver is thickness averaged.
    x, y = np.meshgrid(np.linspace(0, c.length, 9), np.linspace(0, c.width, 7))
    xy = np.column_stack((x.ravel(), y.ravel()))
    p = np.vstack(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (-c.thickness / 2, c.thickness / 2)]
    )
    return p, np.repeat([[0.0, 0, -1], [0.0, 0, 1]], len(xy), axis=0)


def output(r):
    q = np.column_stack((r["x"].ravel(), r["y"].ravel(), np.zeros(r["x"].size)))
    return q, targets(r).reshape(-1, 3)


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "local_energy_relative",
                "global_energy_relative",
                "source_fraction_relative",
                "temperature_lower_violation",
            )
        )
        > 1e-8
    ):
        raise ValueError(f"Native board energy or positivity failed: {d}")
    if d.get("discrete_mode_relative_l2", 0) > 1e-9:
        raise ValueError("Discrete analytical mode failed")
    if d.get("analytic_relative_l2", 0) > 0.02:
        raise ValueError("Continuum thermal reference accuracy failed")


def simulate_native(g, o, folder, *, config=None, screen=True):
    c = config or config_for(g, o)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    p, n = geometry(c)
    q, y = output(r)
    np.savez_compressed(folder / "native_fields.npz", **r, query_m=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=p,
        normals=n,
        groups=np.zeros(len(p), int),
        boundary_points_m=p,
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "configuration": asdict(c),
                "diagnostics": d,
                "solver": "Native conservative 2D thickness-averaged anisotropic thermal FV/backward Euler",
                "scope": "Ordinary civil circuit board; prescribed localized heating and two face ambient films, edge insulation, no through-thickness resolution, package/junctions/vias, CFD or product thermal qualification. Power switch/cooldown distinct from prior steady resolved package and server cases.",
                "production_approved": False,
                "representation": "Actual board top/bottom context cloud; native thermal cells are midplane thickness averages, full cell edges and source fractions plus temperature/power history.",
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
            for k in (
                "x_edges",
                "y_edges",
                "x",
                "y",
                "times",
                "source_fractions",
                "input_w",
                "temperature_rise_k",
            )
        }
        q2, y = output(r)
        if (
            not np.array_equal(a["query_m"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-7)
        ):
            raise ValueError("Archived board target mismatch")
        d = audit(c, r)
        if screen:
            native_check(d)
        return d


def predicted_ledger(c, predicted):
    y = np.asarray(predicted)
    if y.shape != (c.nx * c.ny, 3) or not np.isfinite(y).all():
        raise ValueError("Complete finite thermal snapshots required")
    cap = c.capacity * c.thickness * c.length * c.width / (c.nx * c.ny)
    energy = (c.power_a + 0.25 * c.power_b + 0.25 * c.power_a + c.power_b) * c.duration / 3
    scale = max(float(abs(y).max()), 1.0)
    return {
        "nonnegative_violation": max(0.0, float(-y.min())) / scale,
        "peak_order_violation": max(0.0, float(np.max(y[:, 1:] - y[:, :1]))) / scale,
        "storage_upper_violation": max(0.0, float(cap * y[:, -1].sum() - energy))
        / max(energy, 1.0),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil anisotropic electronic board workload switching",
        domain="civil electronics thermal sheet",
        fields=FIELDS,
        field_scale=(20.0, 20.0, 10.0),
        characteristic_length_m=0.20,
        tolerance=0.1,
        geometry_params={
            "length": (0.17, 0.24),
            "width": (0.12, 0.18),
            "thickness": (0.0013, 0.002),
        },
        operating_params={
            "kx": (2.0, 5.0),
            "ky": (1.0, 2.5),
            "htop": (6.0, 12.0),
            "hbottom": (4.0, 8.0),
            "power_a": (1.0, 2.5),
            "power_b": (0.8, 2.0),
            "duration": (150.0, 210.0),
        },
        reference={
            "name": "Native conservative thermal sheet FV and independent uniform/cosine controls",
            "implements": "solver",
            "provenance": "Civil ordinary electronics board; thickness-averaged, prescribed film only; no package calibration or safe rating.",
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
    c = BoardConfig()
    cases = {f"grid_{n}": replace(c, nx=n, ny=3 * n // 4) for n in (16, 32, 48, 64)}
    cases.update({f"steps_{n}": replace(c, steps=n) for n in (30, 60, 120, 240)})
    cases["uniform"] = replace(c, mode="uniform", steps=240)
    cases["insulated_uniform"] = replace(c, mode="uniform", htop=0, hbottom=0)
    cases.update(
        {
            f"cosine_grid_{n}": replace(c, mode="cosine", nx=n, ny=3 * n // 4, steps=240)
            for n in (16, 32, 64)
        }
    )
    cases.update(
        {f"cosine_step_{n}": replace(c, mode="cosine", steps=n) for n in (30, 60, 120, 240)}
    )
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
    gates = {}
    for key in (
        "peak_rise_k",
        "switch_peak_rise_k",
        "final_mean_rise_k",
        "final_peak_rise_k",
        "film_j",
    ):
        for label, a, b in (("mesh", "grid_48", "grid_64"), ("time", "steps_120", "steps_240")):
            change = abs(results[a][key] - results[b][key]) / max(abs(results[b][key]), 1e-12)
            gates[label + "_" + key] = {
                "relative_change": change,
                "threshold": 0.03,
                "passed": change <= 0.03,
            }
    d = {
        "resolutions": results,
        "sensitivity": gates,
        "space_order": [
            float(
                np.log2(
                    results[f"cosine_grid_{n}"]["space_mode_abs_error"]
                    / results[f"cosine_grid_{2 * n}"]["space_mode_abs_error"]
                )
            )
            for n in (16, 32)
        ],
        "time_order": [
            float(
                np.log2(
                    results[f"cosine_step_{n}"]["time_mode_abs_error"]
                    / results[f"cosine_step_{2 * n}"]["time_mode_abs_error"]
                )
            )
            for n in (30, 60, 120)
        ],
        "scope": "Independent exact uniform and cosine mode; physical sheet separate native workload sensitivity.",
    }
    (folder / "results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    return d
