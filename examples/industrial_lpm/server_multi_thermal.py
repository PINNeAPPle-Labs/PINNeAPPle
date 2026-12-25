"""Finite server multi-component board/chassis/air thermal native LPM."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.server_multi_thermal import (
    ServerMultiThermal,
    audit,
    grid,
    plug_exact,
    rc_exact,
    solve,
    topology,
)

CASE_NAME = "server_multi_thermal"
FIELDS = {
    "peak_temperature_rise_k": "K",
    "switch_temperature_rise_k": "K",
    "end_temperature_rise_k": "K",
}


def config_for(g, o):
    return ServerMultiThermal(**g, **o)


def geometry(c, r):
    # Finite layer cell top faces: context includes actual package, chassis,
    # board and air volumes, not guessed geometry or a fictitious fin tessellation.
    x = r["points_m"].copy()
    x[:, 2] += r["cell_size_m"][:, 2] / 2
    n = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    ix = np.linspace(0, len(x) - 1, min(800, len(x)), dtype=int)
    return x[ix], n[ix]


def targets(c, r):
    t = r["temperature_rise_k"]
    return r["points_m"], np.column_stack((t.max(axis=0), t[c.stage1_steps], t[-1]))


def native_check(d):
    if (
        max(
            d[k]
            for k in (
                "mass_relative",
                "global_flow_relative",
                "local_energy_relative",
                "global_energy_relative",
                "step_energy_relative",
                "volume_relative",
                "source_relative",
            )
        )
        > 1e-8
        or d["negative_rise"] > 1e-8
    ):
        raise ValueError(f"Native server thermal verification failed: {d}")


def simulate_native(g, o, folder, *, config=None):
    c = config_for(g, o) if config is None else config
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    r = solve(c)
    d = audit(c, r)
    native_check(d)
    x, n = geometry(c, r)
    q, y = targets(c, r)
    np.savez_compressed(folder / "native_fields.npz", **r, query=q, target=y)
    np.savez_compressed(
        folder / "geometry.npz",
        points_m=x,
        normals=n,
        groups=np.zeros(len(x), int),
        layer_id=r["layer_id"],
        component_id=r["component_id"],
        cell_centers_m=r["points_m"],
        cell_size_m=r["cell_size_m"],
    )
    (folder / "provenance.json").write_text(
        json.dumps(
            {
                "solver": "PINNeAPPle finite multi-sheet server and prescribed air-lane thermal FV",
                "configuration": asdict(c),
                "diagnostics": d,
                "scope": "Finite chassis/board/component sheets and free air height, two CPU/two GPU/four memory footprints, board contact and four mount contacts, gap/convection, prescribed parallel lane flow and thermal diffusion. Equivalent component fin-film coefficients, no resolved fins/fan turbulence or product calibration. CPU-heavy to GPU-heavy load switch then cooldown.",
                "representation": "All native solid/air cell temperatures at every step, conductance and advection topology, exact footprints; model labels peak, switch and end temperature rises.",
                "production_approved": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return x, n, q, y


def audit_native(path, g, o, q, target, *, config=None):
    c = config_for(g, o) if config is None else config
    with np.load(path, allow_pickle=False) as a:
        r = {k: a[k] for k in a.files if k not in ("query", "target")}
        q2, y = targets(c, r)
        if (
            not np.array_equal(a["query"], q2)
            or not np.array_equal(a["target"], y)
            or not np.allclose(q, q2, rtol=1e-6, atol=1e-8)
            or not np.allclose(target, y, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("Native server dataset mismatch")
        d = audit(c, r)
        native_check(d)
        return d


def predicted_ledger(c, p):
    g = grid(c)
    m = topology(c, g)
    p = np.asarray(p, float)
    if p.shape != (len(g["layer_id"]), 3):
        raise ValueError("Expected complete native server cells")
    scale = max(float(np.max(abs(p))), 1.0)
    inputs1 = float(c.stage1_s * m["source_w"].sum(axis=0) @ np.array([1.0, 0.25, 1.0]))
    inputs2 = float(c.stage2_s * m["source_w"].sum(axis=0) @ np.array([0.45, 1.0, 1.0]))
    stored1 = float(m["capacity_j_k"] @ p[:, 1])
    storedend = float(m["capacity_j_k"] @ p[:, 2])
    return {
        "negative_rise_scaled": float(max(0.0, -np.min(p)) / scale),
        "switch_exceeds_peak_scaled": float(max(0.0, np.max(p[:, 1] - p[:, 0])) / scale),
        "end_exceeds_peak_scaled": float(max(0.0, np.max(p[:, 2] - p[:, 0])) / scale),
        "switch_energy_excess_scaled": float(max(0.0, stored1 - inputs1) / max(inputs1, 1.0)),
        "end_energy_excess_scaled": float(
            max(0.0, storedend - inputs1 - inputs2) / max(inputs1 + inputs2, 1.0)
        ),
    }


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Civil server multi-component board/chassis air-lane thermal reference",
        domain="civil server electronics thermal laboratory",
        fields=FIELDS,
        field_scale=(30.0, 20.0, 20.0),
        characteristic_length_m=0.6,
        tolerance=0.1,
        geometry_params={
            "length_m": (0.55, 0.65),
            "width_m": (0.40, 0.47),
            "air_height_m": (0.029, 0.034),
            "board_thickness_m": (0.0014, 0.0018),
            "contact_m2k_w": (7e-5, 1.5e-4),
        },
        operating_params={
            "cpu_w": (210.0, 300.0),
            "gpu_w": (330.0, 460.0),
            "ram_w": (30.0, 50.0),
            "supply_m3_s": (0.055, 0.080),
            "flow_skew": (0.05, 0.30),
        },
        reference={
            "name": "Native coupled finite solid and air thermal FV, independent RC and plug heat controls",
            "implements": "solver",
            "provenance": "Illustrative equivalent component films, defined civil server layout; no measured hardware calibration.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("Unsafe case label")
        x, n, q, y = simulate_native(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=x, normals=n, query=q, target=y)

    return p, simulate


def run_convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    c = ServerMultiThermal()
    configs = {
        f"space_{lab}": replace(
            c, refinement=n, stage1_steps=60, stage2_steps=120, cooldown_steps=60
        )
        for lab, n in (("coarse", 1), ("medium", 2), ("fine", 3))
    }
    configs.update(
        {
            f"time_{lab}": replace(c, stage1_steps=n, stage2_steps=2 * n, cooldown_steps=n)
            for lab, n in (("coarse", 15), ("medium", 30), ("fine", 60), ("reference", 120))
        }
    )
    out = {}
    samples = {}
    for label, conf in configs.items():
        _, _, q, y = simulate_native({}, {}, folder / label, config=conf)
        p = folder / label / "native_fields.npz"
        out[label] = audit_native(p, {}, {}, q, y, config=conf)
        if label.startswith("time"):
            with np.load(p, allow_pickle=False) as a:
                samples[label] = {
                    str(t): a["temperature_rise_k"][np.argmin(abs(a["time_s"] - t))]
                    for t in (2.0, 15.0, 17.0, 45.0, 47.0, 60.0)
                }
    ref = samples["time_reference"]
    for label in ("time_coarse", "time_medium", "time_fine"):
        out[label]["sample_l2_vs_reference"] = {
            t: float(np.linalg.norm(v - ref[t]) / max(np.linalg.norm(ref[t]), 1e-12))
            for t, v in samples[label].items()
        }
    rc = {}
    for label, n in (("coarse", 15), ("medium", 30), ("fine", 60)):
        conf = replace(c, control="rc", stage1_steps=n, stage2_steps=2 * n, cooldown_steps=n)
        _, _, q, y = simulate_native({}, {}, folder / ("rc_" + label), config=conf)
        p = folder / ("rc_" + label) / "native_fields.npz"
        with np.load(p, allow_pickle=False) as a:
            rc[label] = rc_exact(conf, a)
    plug = {str(n): plug_exact(replace(c, control="plug", refinement=n)) for n in (1, 2, 3)}
    data = {
        "resolutions": out,
        "independent_rc": rc,
        "independent_plug": plug,
        "space": "Same finite footprints and layers, 1/2/3 interval subdivisions; .25s timestep.",
        "time": "Same actual geometry, 1/.5/.25/.125s, compare nonzero workload warmup and after switches.",
        "control": "Uniform independent two-node exact transient RC and plug advection-only steady outlet heating (not resolved full server airflow).",
    }
    (folder / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data
