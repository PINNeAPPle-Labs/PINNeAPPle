"""Independent analytical heat/hydraulic/mechanics and wear/fatigue tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.oilfield import PipeIntegrityConfig, solve_pipe_integrity
from pinneapple_simulation.oilfield.pipe_integrity import lame_stress


def small(**kwargs):
    return replace(
        PipeIntegrityConfig(axial_cells=4, radial_cells=3, cycles=2, cycle_s=300.0, step_s=10.0),
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"axial_cells": 1},
        {"radial_cells": 1},
        {"fluid_viscosity_pa_s": 0},
        {"corrosion_rate_ref_m_s": -1},
        {"remaining_threshold_fraction": 1},
        {"cycles": 0},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        small(**kwargs)


def test_lame_traction_and_hydrostatic_limit():
    pi, po, ri, ro = 8e6, 2e6, 0.04, 0.05
    radial, hoop, axial, vm = lame_stress(pi, po, ri, ro, np.array([ri, ro]))
    np.testing.assert_allclose(radial, [-pi, -po], rtol=1e-12)
    A = (pi * ri**2 - po * ro**2) / (ro**2 - ri**2)
    B = (pi - po) * ri**2 * ro**2 / (ro**2 - ri**2)
    np.testing.assert_allclose(hoop, A + B / np.array([ri, ro]) ** 2)
    np.testing.assert_allclose(axial, A)
    np.testing.assert_allclose(vm, np.sqrt(3) * abs(B) / np.array([ri, ro]) ** 2)
    equal = lame_stress(pi, pi, ri, ro, np.array([ri, ro]))
    np.testing.assert_allclose(equal[:3], -pi)
    np.testing.assert_allclose(equal[3], 0.0)


def test_uniform_static_limit_no_corrosion_or_damage():
    c = small(
        pressure_head_pa=0.0,
        pressure_amplitude_pa=0.0,
        corrosion_rate_ref_m_s=0.0,
        fluid_initial_k=350.0,
        wall_initial_k=350.0,
        inlet_mean_k=350.0,
        inlet_amplitude_k=0.0,
        outlet_reservoir_k=350.0,
        ambient_k=350.0,
    )
    r = solve_pipe_integrity(c)
    np.testing.assert_allclose(r.pressure_pa, c.pressure_reference_pa, rtol=0, atol=1e-5)
    np.testing.assert_allclose(r.fluid_temperature_k, 350.0, atol=1e-8)
    np.testing.assert_allclose(r.wall_temperature_k, 350.0, atol=1e-8)
    np.testing.assert_allclose(r.inner_radius_m, c.inner_radius_m)
    np.testing.assert_allclose(r.damage_index, 0.0, atol=1e-18)
    assert not r.threshold_observed.any()


def test_isothermal_constant_corrosion_analytic_threshold():
    c = small(
        pressure_head_pa=0.0,
        pressure_amplitude_pa=0.0,
        corrosion_rate_ref_m_s=1e-7,
        activation_j_mol=0.0,
        remaining_threshold_fraction=0.999,
        fluid_initial_k=350.0,
        wall_initial_k=350.0,
        inlet_mean_k=350.0,
        inlet_amplitude_k=0.0,
        outlet_reservoir_k=350.0,
        ambient_k=350.0,
    )
    r = solve_pipe_integrity(c)
    rate = c.corrosion_rate_ref_m_s * (
        1 + 0.20 * np.sin(2 * np.pi * (np.arange(c.axial_cells) + 0.5) / c.axial_cells)
    )
    expected = c.inner_radius_m + r.time_s[:, None] * rate
    np.testing.assert_allclose(r.inner_radius_m, expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(r.fluid_temperature_k, 350.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(r.wall_temperature_k, 350.0, rtol=0, atol=1e-8)
    expected_removed = (
        np.pi * c.dx_m * (expected[-1] ** 2 - expected[0] ** 2) * c.wall_capacity_j_m3_k * 350.0
    )
    np.testing.assert_allclose(
        r.step_wall_removed_energy_j.sum(axis=0), expected_removed, rtol=1e-9
    )
    assert r.threshold_observed.all()
    np.testing.assert_allclose(
        r.threshold_observation_time_s,
        (1 - c.remaining_threshold_fraction) * c.wall_thickness_m / rate,
        rtol=1e-8,
    )


def test_independent_fluid_and_wall_energy_and_damage():
    c = small()
    r = solve_pipe_integrity(c)
    dt = np.diff(r.time_s)
    np.testing.assert_allclose(
        r.fluid_mass_kg[-1].sum() - r.fluid_mass_kg[0].sum(),
        dt @ (r.step_mass_flux_kg_s[:, 0] - r.step_mass_flux_kg_s[:, -1]),
        rtol=1e-7,
        atol=1e-7,
    )
    edges = r.inner_radius_m[:, :, None] + (
        c.outer_radius_m - r.inner_radius_m[:, :, None]
    ) * np.linspace(0, 1, c.radial_cells + 1)
    E = (r.fluid_mass_kg * r.fluid_temperature_k * c.fluid_cp_j_kg_k).sum(axis=1) + (
        np.pi * c.dx_m * np.diff(edges**2, axis=-1) * r.wall_temperature_k * c.wall_capacity_j_m3_k
    ).sum(axis=(1, 2))
    net = dt @ (
        r.step_boundary_heat_w[:, 0]
        - r.step_boundary_heat_w[:, 1]
        - r.step_outer_heat_w.sum(axis=1)
    )
    assert E[-1] - E[0] == pytest.approx(
        net - r.step_wall_removed_energy_j.sum(), rel=1e-8, abs=1e-5
    )
    assert np.all(np.diff(r.damage_index, axis=0) >= 0.0)
    assert np.all(np.diff(r.remaining_thickness_m, axis=0) <= 0.0)
    count = int(np.ceil(c.cycle_s / c.step_s))
    ranges = np.stack(
        [np.ptp(r.inner_hoop_pa[i * count : (i + 1) * count + 1], axis=0) for i in range(c.cycles)]
    )
    np.testing.assert_allclose(
        r.damage_index[-1],
        ((ranges / c.sn_reference_range_pa) ** c.sn_exponent).sum(axis=0) / c.sn_reference_cycles,
    )


def test_time_refinement():
    c = small(cycles=1)
    runs = [solve_pipe_integrity(replace(c, step_s=dt)) for dt in (20.0, 10.0, 2.5)]
    err = [
        np.linalg.norm(x.wall_temperature_k[-1] - runs[-1].wall_temperature_k[-1]) for x in runs[:2]
    ]
    assert 0 < err[1] < err[0]


def test_radial_refinement():
    c = small(cycles=1, step_s=2.0, corrosion_rate_ref_m_s=0.0)
    runs = [solve_pipe_integrity(replace(c, radial_cells=n)) for n in (3, 6, 12)]
    fine = runs[-1].wall_temperature_k[-1]
    weights = np.diff(np.linspace(c.inner_radius_m, c.outer_radius_m, 13) ** 2)
    err = []
    for r in runs[:2]:
        n = r.config.radial_cells
        block = 12 // n
        avg = (fine * weights).reshape(c.axial_cells, n, block).sum(axis=2) / weights.reshape(
            n, block
        ).sum(axis=1)
        err.append(np.sqrt(np.mean((r.wall_temperature_k[-1] - avg) ** 2)))
    assert 0 < err[1] < err[0]


def test_native_archive_tamper(tmp_path):
    from examples.industrial_lpm.pipe_integrity import audit_native, native_fields

    g = {"length_m": 240.0, "inner_radius_m": 0.035, "wall_thickness_m": 0.012}
    o = {"cycles": 1, "cycle_s": 150.0, "step_s": 10.0}
    _, q, t = native_fields(g, o, tmp_path / "case")
    path = tmp_path / "case/native_fields.npz"
    assert audit_native(path, g, o, q, t) < 1e-9
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    a["step_mass_flux_kg_s"][0, 0] += 0.01
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="hydraulic"):
        audit_native(path, g, o, q, t)
    a["step_mass_flux_kg_s"][0, 0] -= 0.01
    a["damage_index"][-1, 0] += 0.1
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="damage"):
        audit_native(path, g, o, q, t)
