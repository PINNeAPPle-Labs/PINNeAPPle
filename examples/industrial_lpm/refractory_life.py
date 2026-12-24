"""Receding two-layer refractory radial finite-volume source and LPM adapter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.metallurgy.refractory_life import (
    LIMITATIONS,
    RefractoryConfig,
    radial_edges,
    solve_refractory_life,
)

from .industrial_geometry import revolve_profile

CASE_NAME = "refractory_recession_life"
FIELDS = {"temperature_k": "K", "recession_m": "m"}


def config_for(g, o):
    return RefractoryConfig(**g, **o)


def geometry(c, inner):
    """Faceted annular envelope for actual axisymmetric radial grid context."""
    return revolve_profile(
        [0.0, c.height_m],
        [inner, inner],
        [c.outer_radius_m, c.outer_radius_m],
        sectors=32,
        radial=4,
    )[0]


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_refractory_life(c)
    initial_edges = radial_edges(c, c.initial_inner_radius_m)
    final_edges = radial_edges(c, r.inner_radius_m[-1])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = geometry(c, c.initial_inner_radius_m)
    mesh.export(folder)
    geometry(c, r.inner_radius_m[-1]).export(folder / "final_geometry")
    # Predictor inputs never contain the worn geometry: query radial cells in
    # fixed initial reference coordinates. Their final material/radial mapping
    # is archived separately. The repeated recession scalar is a uniform radial
    # case-wide value, not a spatially varying wear prediction.
    q = np.column_stack(
        (
            0.5 * (initial_edges[:-1] + initial_edges[1:]),
            np.zeros(len(initial_edges) - 1),
            np.full(len(initial_edges) - 1, c.height_m / 2),
        )
    )
    physical_final_q = q.copy()
    physical_final_q[:, 0] = 0.5 * (final_edges[:-1] + final_edges[1:])
    target = np.column_stack((r.temperature_k[-1], np.full(len(q), r.recession_m[-1])))
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        inner_radius_m=r.inner_radius_m,
        temperature_k=r.temperature_k,
        energy_j=r.energy_j,
        step_hot_bulk_k=r.step_hot_bulk_k,
        step_hot_surface_k=r.step_hot_surface_k,
        step_boundary_power_w=r.step_boundary_power_w,
        step_wear_rate_m_s=r.step_wear_rate_m_s,
        step_removed_volume_m3=r.step_removed_volume_m3,
        step_removed_temperature_k=r.step_removed_temperature_k,
        step_removed_energy_j=r.step_removed_energy_j,
        cumulative_hot_in_j=r.cumulative_hot_in_j,
        cumulative_cold_out_j=r.cumulative_cold_out_j,
        cumulative_removed_energy_j=r.cumulative_removed_energy_j,
        relative_energy_residual=r.relative_energy_residual,
        threshold_observed=r.threshold_time_s is not None,
        threshold_observation_time_s=c.duration_s
        if r.threshold_time_s is None
        else r.threshold_time_s,
        initial_edges_m=initial_edges,
        final_edges_m=final_edges,
        native_final_query_m=physical_final_q,
        lpm_query_m=q,
        lpm_target=target,
    )
    meta = {
        "solver": "PINNeAPPle native receding two-layer radial finite volumes with conservative enthalpy remap",
        "solver_module": "pinneapple_simulation.metallurgy.refractory_life",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "query_semantics": "Initial reference cell-center coordinates; mapped to final radial cells by layer index, not final position inputs. Recession is a repeated global scalar.",
        "geometry_semantics": "Initial and final faceted cylinder envelopes, actual heat solver is axisymmetric radial; not 3D solver meshes",
        "threshold_semantics": "Right-censored if threshold not crossed by report horizon; no predicted actual service life",
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, target


def audit_native_ledger(path, g, o, query, target):
    """Independent heat flux, recession law, conservative remap and event audit.

    Every step's actual recorded state is used; recompute bath/film powers,
    chemistry/abrasion speed, removed enthalpy, all retained-cell updates and
    threshold crossing without trusting the solver's precomputed residual.
    """
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    keys = (
        "time_s",
        "inner_radius_m",
        "temperature_k",
        "energy_j",
        "step_hot_bulk_k",
        "step_hot_surface_k",
        "step_boundary_power_w",
        "step_wear_rate_m_s",
        "step_removed_volume_m3",
        "step_removed_temperature_k",
        "step_removed_energy_j",
        "cumulative_hot_in_j",
        "cumulative_cold_out_j",
        "cumulative_removed_energy_j",
        "initial_edges_m",
        "final_edges_m",
        "native_final_query_m",
        "lpm_query_m",
        "lpm_target",
        "threshold_observed",
        "threshold_observation_time_s",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in keys):
        raise ValueError("missing or nonfinite native refractory evidence")
    times, rad, temp = a["time_s"], a["inner_radius_m"], a["temperature_k"]
    n = len(times) - 1
    nw, nb = c.working_cells, c.backing_cells
    nc = nw + nb
    if (
        times.ndim != 1
        or n < 1
        or rad.shape != (n + 1,)
        or temp.shape != (n + 1, nc)
        or np.any(np.diff(times) <= 0)
        or times[0] != 0.0
        or not np.isclose(times[-1], c.duration_s, rtol=0, atol=1e-8)
        or not np.isclose(rad[0], c.initial_inner_radius_m, rtol=0, atol=1e-12)
        or np.any(np.diff(rad) < 0)
        or rad[-1] > c.interface_m - 0.08 * c.working_thickness_m
        or not np.allclose(temp[0], c.initial_temperature_k, rtol=0, atol=1e-12)
        or temp.min()
        < min(c.initial_temperature_k, c.cold_bulk_k, c.hot_mean_k - c.hot_amplitude_k) - 1e-7
        or temp.max() > max(c.initial_temperature_k, c.hot_mean_k + c.hot_amplitude_k) + 1e-7
    ):
        raise ValueError("native time/radius/thermal history invalid")
    dt = np.diff(times)
    for key in ("step_boundary_power_w", "step_wear_rate_m_s"):
        if a[key].shape != (n, 2):
            raise ValueError("invalid native vector ledger dimensions")
    for key in (
        "step_hot_bulk_k",
        "step_hot_surface_k",
        "step_removed_volume_m3",
        "step_removed_temperature_k",
        "step_removed_energy_j",
    ):
        if a[key].shape != (n,):
            raise ValueError("invalid native step ledger dimensions")
    # Independent vectorised radial geometry and resistance reconstruction.
    working = rad[:, None] + (c.interface_m - rad[:, None]) * np.linspace(0, 1, nw + 1)
    back = np.broadcast_to(np.linspace(c.interface_m, c.outer_radius_m, nb + 1)[1:], (n + 1, nb))
    edges = np.concatenate((working, back), axis=1)
    mid = 0.5 * (edges[:, :-1] + edges[:, 1:])
    vol = np.pi * c.height_m * np.diff(edges**2, axis=1)
    ks = np.array([c.working_k_w_m_k] * nw + [c.backing_k_w_m_k] * nb)
    cap = np.array([c.working_capacity_j_m3_k] * nw + [c.backing_capacity_j_m3_k] * nb)
    area_factor = 2 * np.pi * c.height_m
    resistance_left = np.log(mid[:-1] / edges[:-1, :-1]) / (area_factor * ks)
    resistance_right = np.log(edges[:-1, 1:] / mid[:-1]) / (area_factor * ks)
    filmhot = 1 / (area_factor * rad[:-1] * c.hot_film_w_m2_k)
    filmcold = 1 / (area_factor * c.outer_radius_m * c.cold_film_w_m2_k)
    bath = c.hot_mean_k + c.hot_amplitude_k * np.cos(2 * np.pi * times[:-1] / c.cycle_s)
    qhot = (bath - temp[:-1, 0]) / (filmhot + resistance_left[:, 0])
    qcold = (temp[:-1, -1] - c.cold_bulk_k) / (filmcold + resistance_right[:, -1])
    surf = bath - qhot * filmhot
    internal = (temp[:-1, :-1] - temp[:-1, 1:]) / (
        resistance_right[:, :-1] + resistance_left[:, 1:]
    )
    faces = np.column_stack((qhot, internal, qcold))
    after = temp[:-1] + dt[:, None] * (faces[:, :-1] - faces[:, 1:]) / (vol[:-1] * cap)
    chem = (
        c.corrosion_at_ref_m_s
        * c.chemical_activity
        * np.exp(c.activation_j_mol / 8.31446261815324 * (1 / c.reference_temperature_k - 1 / surf))
    )
    abrasive = np.full(n, c.abrasion_rate_m_s * c.abrasion_index)
    vr = chem + abrasive
    rv = np.pi * c.height_m * np.diff(rad**2)
    removed = rv * c.working_capacity_j_m3_k * after[:, 0]
    if (
        not np.allclose(bath, a["step_hot_bulk_k"], rtol=1e-12, atol=1e-8)
        or not np.allclose(surf, a["step_hot_surface_k"], rtol=1e-12, atol=1e-8)
        or not np.allclose(
            np.column_stack((qhot, qcold)), a["step_boundary_power_w"], rtol=1e-10, atol=1e-6
        )
        or not np.allclose(
            np.column_stack((chem, abrasive)), a["step_wear_rate_m_s"], rtol=1e-10, atol=1e-15
        )
        or not np.allclose(np.diff(rad), vr * dt, rtol=1e-8, atol=1e-12)
        or np.any(np.diff(rad) > 0.2500001 * np.diff(edges[:-1], axis=1)[:, 0] + 1e-12)
        or not np.allclose(a["step_removed_volume_m3"], rv, rtol=1e-10, atol=1e-12)
        or not np.allclose(a["step_removed_temperature_k"], after[:, 0], rtol=1e-10, atol=1e-7)
        or not np.allclose(a["step_removed_energy_j"], removed, rtol=1e-10, atol=1e-4)
    ):
        raise ValueError("native boundary/recession/removed enthalpy recurrence failed")
    # Independent layer-wise overlap remap in squared-radius coordinate.
    low = np.maximum(edges[1:, :nw, None] ** 2, edges[:-1, None, :nw] ** 2)
    high = np.minimum(edges[1:, 1 : nw + 1, None] ** 2, edges[:-1, None, 1 : nw + 1] ** 2)
    weights = np.maximum(0.0, high - low)
    expected_work = np.einsum("nij,nj->ni", weights, after[:, :nw]) / np.diff(
        edges[1:, : nw + 1] ** 2, axis=1
    )
    if not np.allclose(
        temp[1:], np.column_stack((expected_work, after[:, nw:])), rtol=1e-9, atol=1e-7
    ):
        raise ValueError("native temperature remap recurrence failed")
    energy = (temp * vol * cap).sum(axis=1)
    hot = np.r_[0.0, np.cumsum(dt * qhot)]
    cold = np.r_[0.0, np.cumsum(dt * qcold)]
    rem = np.r_[0.0, np.cumsum(removed)]
    for key, recomputed in (
        ("energy_j", energy),
        ("cumulative_hot_in_j", hot),
        ("cumulative_cold_out_j", cold),
        ("cumulative_removed_energy_j", rem),
    ):
        if a[key].shape != (n + 1,) or not np.allclose(a[key], recomputed, rtol=1e-10, atol=1e-3):
            raise ValueError("native cumulative energy ledger mismatch")
    threshold = c.interface_m - c.threshold_remaining_fraction * c.working_thickness_m
    idx = np.flatnonzero(rad >= threshold)
    if len(idx):
        j = idx[0]
        event = times[j - 1] + (threshold - rad[j - 1]) / (rad[j] - rad[j - 1]) * dt[j - 1]
        observed = True
    else:
        event = c.duration_s
        observed = False
    if (
        a["threshold_observed"].shape != ()
        or bool(a["threshold_observed"]) != observed
        or not np.isclose(float(a["threshold_observation_time_s"]), event, rtol=1e-9, atol=1e-6)
    ):
        raise ValueError("native threshold crossing/censoring mismatch")
    q_expected = np.column_stack((mid[0], np.zeros(nc), np.full(nc, c.height_m / 2)))
    q_final = q_expected.copy()
    q_final[:, 0] = mid[-1]
    target_expected = np.column_stack((temp[-1], np.full(nc, rad[-1] - rad[0])))
    if (
        not np.allclose(a["lpm_query_m"], q_expected, rtol=0, atol=1e-12)
        or not np.allclose(a["native_final_query_m"], q_final, rtol=0, atol=1e-12)
        or not np.allclose(a["initial_edges_m"], edges[0], rtol=0, atol=1e-12)
        or not np.allclose(a["final_edges_m"], edges[-1], rtol=0, atol=1e-12)
        or not np.allclose(a["lpm_target"], target_expected, rtol=0, atol=1e-12)
        or not np.allclose(query, q_expected, rtol=1e-6, atol=1e-7)
        or not np.allclose(target, target_expected, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native reference coordinate or target misalignment")
    residual = energy - energy[0] - hot + cold + rem
    scale = np.maximum(1.0, abs(energy[0]) + abs(hot) + abs(cold) + abs(rem))
    return float(np.max(np.abs(residual / scale)))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Receding refractory lining thermal and material-loss reference",
        domain="civil steel industry / refractory research",
        fields=FIELDS,
        field_scale=(1500.0, 0.03),
        characteristic_length_m=3.0,
        geometry_params={
            "initial_inner_radius_m": (1.2, 1.8),
            "working_thickness_m": (0.12, 0.18),
            "backing_thickness_m": (0.07, 0.11),
        },
        operating_params={
            "hot_mean_k": (1450.0, 1600.0),
            "hot_amplitude_k": (100.0, 220.0),
            "cycle_s": (3000.0, 5000.0),
            "duration_s": (16000.0, 24000.0),
            "chemical_activity": (0.65, 1.3),
            "abrasion_index": (0.5, 1.5),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle conservative moving-radial FV",
            "implements": "solver",
            "provenance": "Actual radial thermal and recession histories with independent material/energy and threshold audit",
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
