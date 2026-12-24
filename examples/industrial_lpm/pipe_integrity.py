"""Integrated civil pipe integrity native FV and axial section LPM adapter."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.oilfield.pipe_integrity import (
    LIMITATIONS,
    PipeIntegrityConfig,
    solve_pipe_integrity,
)

from .industrial_geometry import revolve_profile

CASE_NAME = "integrated_pipe_integrity"
FIELDS = {
    "pressure_pa": "Pa",
    "fluid_temperature_k": "K",
    "inner_wall_cell_temperature_k": "K",
    "remaining_thickness_m": "m",
    "inner_hoop_pa": "Pa",
    "damage_index": "1",
}


def config_for(g, o):
    return PipeIntegrityConfig(**g, **o)


def geometry(c, ri, z0, z1):
    return revolve_profile(
        [z0, z1], [ri, ri], [c.outer_radius_m, c.outer_radius_m], sectors=24, radial=2
    )[0]


def native_fields(g, o, folder):
    c = config_for(g, o)
    r = solve_pipe_integrity(c)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mesh = geometry(c, c.inner_radius_m, 0.0, c.length_m)
    mesh.export(folder)
    # Preserve each actual final axial section radius, not an invented continuous worn surface.
    for i, ri in enumerate(r.inner_radius_m[-1]):
        geometry(c, ri, i * c.dx_m, (i + 1) * c.dx_m).export(
            folder / "final_sections" / f"section-{i:03d}"
        )
    q = np.column_stack(
        (
            np.zeros(c.axial_cells),
            np.zeros(c.axial_cells),
            (np.arange(c.axial_cells) + 0.5) * c.dx_m,
        )
    )
    target = np.column_stack(
        (
            r.pressure_pa[-1],
            r.fluid_temperature_k[-1],
            r.wall_temperature_k[-1, :, 0],
            r.remaining_thickness_m[-1],
            r.inner_hoop_pa[-1],
            r.damage_index[-1],
        )
    )
    np.savez_compressed(
        folder / "native_fields.npz",
        time_s=r.time_s,
        pressure_pa=r.pressure_pa,
        fluid_mass_kg=r.fluid_mass_kg,
        fluid_temperature_k=r.fluid_temperature_k,
        wall_temperature_k=r.wall_temperature_k,
        inner_radius_m=r.inner_radius_m,
        inner_hoop_pa=r.inner_hoop_pa,
        inner_vm_pa=r.inner_vm_pa,
        damage_index=r.damage_index,
        cycle_stress_range_pa=r.cycle_stress_range_pa,
        threshold_observed=r.threshold_observed,
        threshold_observation_time_s=r.threshold_observation_time_s,
        step_boundary_values=r.step_boundary_values,
        step_mass_flux_kg_s=r.step_mass_flux_kg_s,
        step_corrosion_rate_m_s=r.step_corrosion_rate_m_s,
        step_wall_removed_energy_j=r.step_wall_removed_energy_j,
        step_boundary_heat_w=r.step_boundary_heat_w,
        step_outer_heat_w=r.step_outer_heat_w,
        mass_residual=r.mass_residual,
        energy_residual=r.energy_residual,
        lpm_query_m=q,
        lpm_target=target,
    )
    meta = {
        "solver": "PINNeAPPle axial weak-compressible FV pressure, radial wall/axial fluid sensible heat, Lamé and cycle damage",
        "solver_module": "pinneapple_simulation.oilfield.pipe_integrity",
        "scheme_version": 1,
        "configuration": asdict(c),
        "geometry": g,
        "operating": o,
        "diagnostics": r.diagnostics(),
        "query_semantics": "Initial axial centerline section coordinates, pressure/temperature/remaining thickness and local outer metrics; hoop stress pressure-only at actual inner radius, damage index at axial section.",
        "geometry_semantics": "Initial annular envelope and separate exact-radius final axial section envelopes; not conforming 3-D FEM or wound geometry.",
        "limitations": LIMITATIONS,
    }
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return mesh, q, target


def audit_native(path, g, o, query, target):
    """Independent mass/heat, Lamé stress and corrosion/cycle recurrence audit."""
    c = config_for(g, o)
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    keys = (
        "time_s",
        "pressure_pa",
        "fluid_mass_kg",
        "fluid_temperature_k",
        "wall_temperature_k",
        "inner_radius_m",
        "inner_hoop_pa",
        "inner_vm_pa",
        "damage_index",
        "cycle_stress_range_pa",
        "threshold_observed",
        "threshold_observation_time_s",
        "step_boundary_values",
        "step_mass_flux_kg_s",
        "step_corrosion_rate_m_s",
        "step_wall_removed_energy_j",
        "step_boundary_heat_w",
        "step_outer_heat_w",
        "lpm_query_m",
        "lpm_target",
    )
    if any(k not in a or not np.isfinite(a[k]).all() for k in keys):
        raise ValueError("missing/nonfinite integrity history")
    t = a["time_s"]
    n = len(t) - 1
    nx, nr = c.axial_cells, c.radial_cells
    count = int(np.ceil(c.cycle_s / c.step_s))
    dt = c.cycle_s / count
    P, m, T, W, ri, H, VM, D = [
        a[k]
        for k in (
            "pressure_pa",
            "fluid_mass_kg",
            "fluid_temperature_k",
            "wall_temperature_k",
            "inner_radius_m",
            "inner_hoop_pa",
            "inner_vm_pa",
            "damage_index",
        )
    ]
    if (
        n != c.cycles * count
        or not np.allclose(t, np.arange(n + 1) * dt, rtol=0, atol=1e-8)
        or not all(v.shape == (n + 1, nx) for v in (P, m, T, ri, H, VM, D))
        or W.shape != (n + 1, nx, nr)
        or np.any(np.diff(ri, axis=0) < 0)
        or not np.allclose(ri[0], c.inner_radius_m, atol=1e-12, rtol=0)
        or np.any(c.outer_radius_m - ri < 0.8 * c.wall_thickness_m)
        or not np.allclose(P[0], c.pressure_reference_pa)
        or not np.allclose(T[0], c.fluid_initial_k)
        or not np.allclose(W[0], c.wall_initial_k)
        or not np.allclose(D[0], 0.0)
    ):
        raise ValueError("native geometry/history invalid")
    shape = {
        "step_boundary_values": (n, 4),
        "step_mass_flux_kg_s": (n, nx + 1),
        "step_corrosion_rate_m_s": (n, nx),
        "step_wall_removed_energy_j": (n, nx),
        "step_boundary_heat_w": (n, 2),
        "step_outer_heat_w": (n, nx),
        "cycle_stress_range_pa": (c.cycles, nx),
        "threshold_observed": (nx,),
        "threshold_observation_time_s": (nx,),
    }
    if any(a[k].shape != v for k, v in shape.items()):
        raise ValueError("native pipe ledger shapes invalid")
    # Recover physical boundary controls independently.
    phase = 2 * np.pi * t[1:] / c.cycle_s
    pout = c.pressure_reference_pa + c.pressure_amplitude_pa * np.sin(phase)
    pin = pout + c.pressure_head_pa
    tin = c.inlet_mean_k + c.inlet_amplitude_k * np.sin(phase)
    tout = np.full(n, c.outlet_reservoir_k)
    if not np.allclose(
        a["step_boundary_values"], np.column_stack((pin, pout, tin, tout)), rtol=1e-12, atol=1e-8
    ):
        raise ValueError("native boundary schedule mismatch")
    # Fluid storage and hydraulic flux from actual current geometry/pressure.
    cell_volume = np.pi * c.dx_m * ri**2
    expected_mass = (
        c.fluid_density_kg_m3
        * cell_volume
        * (1 + (P - c.pressure_reference_pa) / c.fluid_bulk_modulus_pa)
    )
    resistance = 8 * c.fluid_viscosity_pa_s * (c.dx_m / 2) / (np.pi * ri[1:] ** 4)
    link = np.column_stack(
        (resistance[:, 0], resistance[:, :-1] + resistance[:, 1:], resistance[:, -1])
    )
    boundary_P = np.column_stack((pin, P[1:], pout))
    flux = -c.fluid_density_kg_m3 * np.diff(boundary_P, axis=1) / link
    if (
        not np.allclose(expected_mass, m, rtol=1e-11, atol=1e-8)
        or not np.allclose(flux, a["step_mass_flux_kg_s"], rtol=1e-8, atol=1e-8)
        or not np.allclose(
            np.diff(m, axis=0), dt * (flux[:, :-1] - flux[:, 1:]), rtol=1e-7, atol=1e-7
        )
    ):
        raise ValueError("native hydraulic mass/flux recurrence mismatch")
    # Independent corrosion and retained wall overlap from old fluid temperature.
    x = (np.arange(nx) + 0.5) / nx
    rate = (
        c.corrosion_rate_ref_m_s
        * c.corrosion_activity
        * (1 + 0.20 * np.sin(2 * np.pi * x))
        * np.exp(c.activation_j_mol / 8.31446261815324 * (1 / c.corrosion_reference_k - 1 / T[:-1]))
    )
    if not np.allclose(
        rate, a["step_corrosion_rate_m_s"], rtol=1e-10, atol=1e-15
    ) or not np.allclose(np.diff(ri, axis=0), dt * rate, rtol=1e-8, atol=1e-12):
        raise ValueError("native corrosion recurrence mismatch")
    edges = ri[:, :, None] + (c.outer_radius_m - ri[:, :, None]) * np.linspace(0, 1, nr + 1)
    center = 0.5 * (edges[:, :, :-1] + edges[:, :, 1:])
    volume = np.pi * c.dx_m * np.diff(edges**2, axis=2)
    low = np.maximum(edges[1:, :, :-1, None] ** 2, edges[:-1, :, None, :-1] ** 2)
    high = np.minimum(edges[1:, :, 1:, None] ** 2, edges[:-1, :, None, 1:] ** 2)
    overlap = np.pi * c.dx_m * np.maximum(0.0, high - low)
    retained = c.wall_capacity_j_m3_k * np.einsum("tijk,tik->tij", overlap, W[:-1])
    removed = np.pi * c.dx_m * np.diff(ri**2, axis=0) * c.wall_capacity_j_m3_k * W[:-1, :, 0]
    if not np.allclose(removed, a["step_wall_removed_energy_j"], rtol=1e-9, atol=1e-5):
        raise ValueError("native corrosion removed sensible energy mismatch")
    fact = 2 * np.pi * c.dx_m
    rin = 1 / (fact * ri[1:] * c.inner_film_w_m2_k) + np.log(center[1:, :, 0] / ri[1:]) / (
        fact * c.wall_k_w_m_k
    )
    rout = np.log(c.outer_radius_m / center[1:, :, -1]) / (fact * c.wall_k_w_m_k) + 1 / (
        fact * c.outer_radius_m * c.outer_film_w_m2_k
    )
    qwall = (T[1:] - W[1:, :, 0]) / rin
    qout = (W[1:, :, -1] - c.ambient_k) / rout
    internal = (
        (W[1:, :, :-1] - W[1:, :, 1:])
        * fact
        * c.wall_k_w_m_k
        / np.log(center[1:, :, 1:] / center[1:, :, :-1])
    )
    radial = np.concatenate((qwall[:, :, None], internal, qout[:, :, None]), axis=2)
    wall_delta = volume[1:] * W[1:] * c.wall_capacity_j_m3_k - retained
    if not np.allclose(
        wall_delta, dt * (radial[:, :, :-1] - radial[:, :, 1:]), rtol=1e-7, atol=1e-4
    ):
        raise ValueError("native radial wall heat recurrence mismatch")
    # Upwind sensible enthalpy from actual new temperature and reconstructed axial flux.
    left = np.column_stack((tin, T[1:]))
    right = np.column_stack((T[1:], tout))
    heat = flux * c.fluid_cp_j_kg_k * np.where(flux >= 0, left, right)
    fluid_delta = c.fluid_cp_j_kg_k * np.diff(m * T, axis=0)
    if (
        not np.allclose(
            fluid_delta, dt * (heat[:, :-1] - heat[:, 1:] - qwall), rtol=1e-7, atol=1e-4
        )
        or not np.allclose(a["step_boundary_heat_w"], heat[:, [0, -1]], rtol=1e-8, atol=1e-5)
        or not np.allclose(a["step_outer_heat_w"], qout, rtol=1e-9, atol=1e-6)
    ):
        raise ValueError("native thermal transport recurrence mismatch")
    total_m = m.sum(axis=1)
    E = (m * T * c.fluid_cp_j_kg_k).sum(axis=1) + (volume * W * c.wall_capacity_j_m3_k).sum(
        axis=(1, 2)
    )
    cm = np.r_[0.0, np.cumsum(dt * (flux[:, 0] - flux[:, -1]))]
    ch = np.r_[0.0, np.cumsum(dt * (heat[:, 0] - heat[:, -1] - qout.sum(axis=1)))]
    cr = np.r_[0.0, np.cumsum(removed.sum(axis=1))]
    mr = (total_m - total_m[0] - cm) / np.maximum(1.0, total_m[0] + np.abs(cm))
    er = (E - E[0] - ch + cr) / np.maximum(1.0, E[0] + np.abs(ch) + np.abs(cr))
    # Independently reconstruct pressure-only inner hoop and von Mises.
    denom = c.outer_radius_m**2 - ri**2
    h = (
        P * (ri**2 + c.outer_radius_m**2) - 2 * c.external_pressure_pa * c.outer_radius_m**2
    ) / denom
    vm = np.sqrt(3) * np.abs(P - c.external_pressure_pa) * c.outer_radius_m**2 / denom
    if not np.allclose(H, h, rtol=1e-11, atol=1e-5) or not np.allclose(
        VM, vm, rtol=1e-11, atol=1e-5
    ):
        raise ValueError("native pressure-only Lame stress mismatch")
    ranges = np.stack([np.ptp(h[i * count : (i + 1) * count + 1], axis=0) for i in range(c.cycles)])
    increments = (ranges / c.sn_reference_range_pa) ** c.sn_exponent / c.sn_reference_cycles
    damage = np.vstack((np.zeros(nx), np.cumsum(increments, axis=0)))[np.arange(n + 1) // count]
    if not np.allclose(
        a["cycle_stress_range_pa"], ranges, rtol=1e-10, atol=1e-5
    ) or not np.allclose(D, damage, rtol=1e-10, atol=1e-12):
        raise ValueError("native stress-cycle/damage recurrence mismatch")
    threshold = c.outer_radius_m - c.remaining_threshold_fraction * c.wall_thickness_m
    observed = ri[-1] >= threshold
    event = np.full(nx, c.duration_s)
    for j in np.flatnonzero(observed):
        i = np.flatnonzero(ri[:, j] >= threshold)[0]
        event[j] = t[i - 1] + dt * (threshold - ri[i - 1, j]) / (ri[i, j] - ri[i - 1, j])
    if not np.array_equal(a["threshold_observed"], observed) or not np.allclose(
        a["threshold_observation_time_s"], event, rtol=1e-9, atol=1e-6
    ):
        raise ValueError("native thickness threshold mismatch")
    expected_q = np.column_stack((np.zeros(nx), np.zeros(nx), (np.arange(nx) + 0.5) * c.dx_m))
    expected_t = np.column_stack(
        (P[-1], T[-1], W[-1, :, 0], c.outer_radius_m - ri[-1], h[-1], D[-1])
    )
    if (
        not np.allclose(a["lpm_query_m"], expected_q, rtol=0, atol=1e-10)
        or not np.allclose(a["lpm_target"], expected_t, rtol=1e-10, atol=1e-6)
        or not np.allclose(query, expected_q, rtol=1e-6, atol=1e-6)
        or not np.allclose(target, expected_t, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("native integrity query/target mismatch")
    return float(max(np.abs(mr).max(), np.abs(er).max()))


def make(case_name, native_dir):
    import pinneapple as pp

    if case_name != CASE_NAME:
        raise ValueError(case_name)
    p = pp.lpm.problem(
        CASE_NAME,
        dim=3,
        title="Integrated civil pipe thermal-hydraulic corrosion and pressure-cycle monitoring",
        domain="civil pipe integrity research",
        fields=FIELDS,
        field_scale=(8e6, 450.0, 450.0, 0.012, 50e6, 0.001),
        characteristic_length_m=300.0,
        geometry_params={
            "length_m": (200.0, 280.0),
            "inner_radius_m": (0.032, 0.038),
            "wall_thickness_m": (0.010, 0.014),
        },
        operating_params={
            "pressure_amplitude_pa": (0.6e6, 1e6),
            "pressure_head_pa": (20000.0, 40000.0),
            "fluid_viscosity_pa_s": (1.0, 1.8),
            "inlet_mean_k": (395.0, 420.0),
            "inlet_amplitude_k": (12.0, 25.0),
            "corrosion_activity": (0.65, 1.35),
            "external_pressure_pa": (1.5e6, 2.5e6),
        },
        tolerance=0.15,
        reference={
            "name": "PINNeAPPle moving wall coupled axial/radial FV and pressure-only Lamé cycles",
            "implements": "solver",
            "provenance": "Native mass/heat, material removal, analytic stress and cycle damage independently re-audited",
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
