"""Tool insert thermal/wear native reference and forward LPM adapter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.machining_wear import (
    CHANNELS,
    LIMITATIONS,
    MachiningWearConfig,
    solve_machining_wear,
    synthetic_observations,
)

from .industrial_geometry import validate_hex

CASE_NAME = "machining_tool_wear"
FIELDS = {
    "temperature_k": "K",
    "peak_temperature_k": "K",
    "wear_depth_m": "m",
    "holder_temperature_k": "K",
}


def config_for(g, o):
    return MachiningWearConfig(**g, **o)


def geometry(c):
    nodes = np.array(
        [
            [0, 0, 0],
            [c.thickness_m, 0, 0],
            [c.thickness_m, c.width_m, 0],
            [0, c.width_m, 0],
            [0, 0, c.height_m],
            [c.thickness_m, 0, c.height_m],
            [c.thickness_m, c.width_m, c.height_m],
            [0, c.width_m, c.height_m],
        ]
    )
    return validate_hex(nodes, [[0, 1, 2, 3, 4, 5, 6, 7]])


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_machining_wear(c)
    mesh = geometry(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh.export(folder)
    q = np.column_stack(
        (r.coordinates_m, np.full(c.cells, c.width_m / 2), np.full(c.cells, c.height_m / 2))
    )
    target = np.column_stack(
        (
            r.insert_temperature_k[-1],
            r.insert_temperature_k.max(axis=0),
            np.full(c.cells, r.wear_depth_m[-1]),
            np.full(c.cells, r.holder_temperature_k[-1]),
        )
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        depth_m=r.coordinates_m,
        insert_temperature_k=r.insert_temperature_k,
        holder_temperature_k=r.holder_temperature_k,
        wear_depth_m=r.wear_depth_m,
        cutting=r.cutting,
        cycle_index=r.cycle_index,
        step_force_n=r.step_force_n,
        step_cut_power_w=r.step_cut_power_w,
        step_tool_heat_w=r.step_tool_heat_w,
        step_surface_k=r.step_surface_k,
        step_wear_velocity_m_s=r.step_wear_velocity_m_s,
        step_heat_out_w=r.step_heat_out_w,
        total_energy_j=r.total_energy_j,
        relative_energy_residual=r.relative_energy_residual,
        threshold_observed=r.threshold_time_s is not None,
        threshold_observation_time_s=c.duration_s
        if r.threshold_time_s is None
        else r.threshold_time_s,
        lpm_query_m=q,
        lpm_target=target,
    )
    np.savez_compressed(folder / "synthetic_observations.npz", **synthetic_observations(r))
    meta = {
        "solver": "PINNeAPPle native FV insert and lumped holder temperature-activated wear",
        "solver_module": "pinneapple_simulation.metallurgy.machining_wear",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "geometry_semantics": "Box envelope for 1-D normal-depth solver; geometry fixed within restricted wear scope.",
        "query_semantics": "Actual normal-depth cell positions; global wear and holder temperature repeated across cells.",
        "observation_semantics": "Seeded noisy synthetic sensors, observed masks, completed interval force/power; no wear or future information as inputs. Forward LPM uses geometry and planned conditions, not sensor readings.",
        "observation_seed": 2027,
        "observation_every_steps": 4,
        "observation_missing_probability": 0.08,
        "regime": {
            "speed_band": "lower" if c.sliding_speed_m_s < 1.8 else "higher",
            "duty_band": "lower" if c.cut_s / (c.cut_s + c.idle_s) < 0.60 else "higher",
        },
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, target


def audit_native(path, g, o, query, target):
    """Independently reconstruct thermal cell balance, force, wear and censor."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    keys = (
        "time_s",
        "depth_m",
        "insert_temperature_k",
        "holder_temperature_k",
        "wear_depth_m",
        "cutting",
        "cycle_index",
        "step_force_n",
        "step_cut_power_w",
        "step_tool_heat_w",
        "step_surface_k",
        "step_wear_velocity_m_s",
        "step_heat_out_w",
        "total_energy_j",
        "threshold_observed",
        "threshold_observation_time_s",
        "lpm_query_m",
        "lpm_target",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in keys):
        raise ValueError("missing or nonfinite tool evidence")
    times, w = a["time_s"], a["wear_depth_m"]
    T, holder = a["insert_temperature_k"], a["holder_temperature_k"]
    n = len(times) - 1
    if (
        times.ndim != 1
        or n < 1
        or T.shape != (n + 1, c.cells)
        or holder.shape != (n + 1,)
        or w.shape != (n + 1,)
        or np.any(np.diff(times) <= 0)
        or times[0] != 0
        or not np.isclose(times[-1], c.duration_s, rtol=0, atol=1e-8)
        or np.any(np.diff(w) < 0)
        or w[0] != 0.0
        or w[-1] > 0.08 * c.thickness_m
        or not np.allclose(T[0], c.ambient_k)
        or holder[0] != c.ambient_k
    ):
        raise ValueError("native tool history invalid")
    for k in (
        "cutting",
        "cycle_index",
        "step_force_n",
        "step_cut_power_w",
        "step_tool_heat_w",
        "step_surface_k",
        "step_wear_velocity_m_s",
    ):
        if a[k].shape != (n,):
            raise ValueError("native tool ledger shape mismatch")
    if a["step_heat_out_w"].shape != (n, 3) or a["total_energy_j"].shape != (n + 1,):
        raise ValueError("native energy shape mismatch")
    dt = np.diff(times)
    midpoint = 0.5 * (times[:-1] + times[1:])
    cycle = np.minimum(c.cycles - 1, np.floor(midpoint / (c.cut_s + c.idle_s)).astype(int))
    active = (midpoint - cycle * (c.cut_s + c.idle_s)) < c.cut_s
    if not np.array_equal(a["cycle_index"], cycle) or not np.array_equal(a["cutting"], active):
        raise ValueError("native duty schedule mismatch")
    for j in range(c.cycles):
        if not np.isclose(dt[(cycle == j) & active].sum(), c.cut_s, rtol=0, atol=1e-8):
            raise ValueError("native cutting interval mismatch")
        if not np.isclose(dt[(cycle == j) & ~active].sum(), c.idle_s, rtol=0, atol=1e-8):
            raise ValueError("native idle interval mismatch")
    force = np.where(
        active, c.cutting_force_n * (1 + c.wear_force_gain * w[:-1] / c.wear_force_scale_m), 0.0
    )
    power = force * c.sliding_speed_m_s
    heat = power * c.tool_heat_fraction
    dx = c.thickness_m / c.cells
    area = c.width_m * c.height_m
    G = c.conductivity_w_m_k * area / dx
    h = np.where(active, c.cut_face_film_w_m2_k, c.idle_face_film_w_m2_k) * area
    surface = (2 * G * T[1:, 0] + h * c.ambient_k + heat) / (2 * G + h)
    coolant = h * (surface - c.ambient_k)
    side_per_cell = (
        c.insert_side_film_w_m2_k * 2 * (c.width_m + c.height_m) * dx * (T[1:] - c.ambient_k)
    )
    holder_out = c.holder_cooling_w_k * (holder[1:] - c.ambient_k)
    interface = (T[1:, -1] - holder[1:]) / (
        dx / (2 * c.conductivity_w_m_k * area) + c.contact_resistance_k_w
    )
    interior = G * (T[1:, :-1] - T[1:, 1:])
    faces = np.column_stack((heat - coolant, interior, interface))
    cap = c.capacity_j_m3_k * area * dx
    cell_res = cap * np.diff(T, axis=0) / dt[:, None] - (
        faces[:, :-1] - faces[:, 1:] - side_per_cell
    )
    holder_res = c.holder_capacity_j_k * np.diff(holder) / dt - interface + holder_out
    if np.max(np.abs(cell_res)) > 1e-6 or np.max(np.abs(holder_res)) > 1e-6:
        raise ValueError("native thermal cell recurrence failed")
    speed = np.where(
        active,
        c.wear_coefficient_ref
        * np.exp(
            c.activation_j_mol
            / 8.31446261815324
            * (1 / c.wear_reference_temperature_k - 1 / surface)
        )
        * (c.normal_force_ratio * force)
        * c.sliding_speed_m_s
        / (c.hardness_pa * area * c.contact_fraction),
        0.0,
    )
    loss = np.column_stack((coolant, side_per_cell.sum(axis=1), holder_out))
    for k, v, atol in (
        ("step_force_n", force, 1e-8),
        ("step_cut_power_w", power, 1e-8),
        ("step_tool_heat_w", heat, 1e-8),
        ("step_surface_k", surface, 1e-8),
        ("step_wear_velocity_m_s", speed, 1e-15),
        ("step_heat_out_w", loss, 1e-8),
    ):
        if not np.allclose(a[k], v, rtol=1e-10, atol=atol):
            raise ValueError("native force/heat/wear recurrence mismatch: " + k)
    if not np.allclose(np.diff(w), speed * dt, rtol=1e-9, atol=1e-15):
        raise ValueError("native wear update mismatch")
    energy = cap * T.sum(axis=1) + c.holder_capacity_j_k * holder
    if not np.allclose(a["total_energy_j"], energy, rtol=1e-11, atol=1e-6):
        raise ValueError("native thermal storage mismatch")
    qi = np.r_[0.0, np.cumsum(dt * heat)]
    qo = np.r_[0.0, np.cumsum(dt * loss.sum(axis=1))]
    relative = (energy - energy[0] - qi + qo) / np.maximum(1.0, abs(energy[0]) + abs(qi) + abs(qo))
    crossed = np.flatnonzero(w >= c.wear_threshold_m)
    if len(crossed):
        j = crossed[0]
        observed = True
        event = times[j - 1] + (c.wear_threshold_m - w[j - 1]) * dt[j - 1] / (w[j] - w[j - 1])
    else:
        observed = False
        event = c.duration_s
    if bool(a["threshold_observed"]) != observed or not np.isclose(
        float(a["threshold_observation_time_s"]), event, rtol=1e-9, atol=1e-7
    ):
        raise ValueError("native wear threshold mismatch")
    depth = (np.arange(c.cells) + 0.5) * dx
    q = np.column_stack((depth, np.full(c.cells, c.width_m / 2), np.full(c.cells, c.height_m / 2)))
    t = np.column_stack(
        (T[-1], T.max(axis=0), np.full(c.cells, w[-1]), np.full(c.cells, holder[-1]))
    )
    if (
        not np.allclose(a["depth_m"], depth, rtol=0, atol=1e-12)
        or not np.allclose(a["lpm_query_m"], q, rtol=0, atol=1e-12)
        or not np.allclose(a["lpm_target"], t, rtol=0, atol=1e-12)
        or not np.allclose(query, q, rtol=1e-6, atol=1e-8)
        or not np.allclose(target, t, rtol=1e-6, atol=1e-8)
    ):
        raise ValueError("native tool target mapping invalid")
    with np.load(Path(path).parent / "synthetic_observations.npz", allow_pickle=False) as sensor:
        sa = dict(sensor)
    ids = np.arange(1, len(times), 4)
    rng = np.random.default_rng(2027)
    actual = np.column_stack((T[ids, 1], holder[ids], force[ids - 1], power[ids - 1]))
    noise = rng.normal(0.0, np.array([1.5, 1.0, 4.0, 7.0]), size=actual.shape)
    mask = rng.random(actual.shape) >= 0.08
    if (
        set(sa) != {"channels", "time_s", "values", "observed", "cutting", "cycle_index"}
        or not np.array_equal(sa["channels"], CHANNELS)
        or not np.array_equal(sa["time_s"], times[ids])
        or not np.array_equal(sa["observed"], mask)
        or not np.array_equal(sa["cutting"], active[ids - 1])
        or not np.array_equal(sa["cycle_index"], cycle[ids - 1])
        or not np.allclose(sa["values"], np.where(mask, actual + noise, 0.0), rtol=1e-10, atol=1e-8)
    ):
        raise ValueError("native synthetic observation reconstruction failed")
    return float(np.max(np.abs(relative)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Cyclic machining insert thermal/wear research",
        domain="civil machining process monitoring",
        fields=FIELDS,
        field_scale=(800.0, 800.0, 0.0001, 500.0),
        characteristic_length_m=0.015,
        geometry_params={
            "thickness_m": (0.005, 0.0075),
            "width_m": (0.010, 0.014),
            "height_m": (0.008, 0.011),
        },
        operating_params={
            "cutting_force_n": (170.0, 270.0),
            "sliding_speed_m_s": (1.3, 2.0),
            "tool_heat_fraction": (0.13, 0.20),
            "cut_s": (12.0, 18.0),
            "idle_s": (8.0, 14.0),
            "cut_face_film_w_m2_k": (80.0, 200.0),
            "idle_face_film_w_m2_k": (300.0, 700.0),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle 1-D FV insert and lumped holder wear reference",
            "implements": "solver",
            "provenance": "Native duty thermal/force/wear, separate synthetic sensor masks and independently reconstructed energy.",
            "licence": "Apache-2.0",
        },
    )

    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}", spec.label):
            raise ValueError("unsafe native label")
        mesh, q, t = native_fields(spec.geometry, spec.operating, Path(native_dir) / spec.label)
        return pp.lpm.case(spec, points=mesh.points, normals=mesh.normals, query=q, target=t)

    return p, simulate
