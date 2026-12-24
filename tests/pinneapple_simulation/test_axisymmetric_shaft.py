"""Independent annular r-z reference checks."""

import numpy as np
import pytest

from pinneapple_simulation.metallurgy.axisymmetric_shaft import (
    AxisymmetricShaftConfig,
    solve_axisymmetric_shaft,
)
from pinneapple_simulation.metallurgy.reduction_shaft import ShaftConfig, solve_reduction_shaft


def test_adabatic_uniform_limit_matches_original():
    config = ShaftConfig(cells=12, duration_s=10, snapshots=4, max_step_s=0.05)
    radial = AxisymmetricShaftConfig(**vars(config), radial_cells=4, wall_h_w_m2_k=0)
    x, y = solve_reduction_shaft(config), solve_axisymmetric_shaft(radial)
    np.testing.assert_allclose(y.annular_average_state, x.state, rtol=3e-13, atol=1e-8)
    np.testing.assert_allclose(y.cumulative_reaction_mol, x.cumulative_reaction_mol, rtol=3e-13)
    assert np.all(y.cumulative_wall_heat_j == 0)


def test_annular_robin_one_step_exact():
    c = AxisymmetricShaftConfig(
        cells=4,
        radial_cells=3,
        duration_s=0.1,
        snapshots=2,
        max_step_s=0.1,
        gas_inlet_k=780,
        solid_inlet_k=780,
        wall_h_w_m2_k=100,
        rate_h2_s=0,
        rate_co_s=0,
        heat_exchange_w_m3_k=0,
        gas_radial_diffusivity_m2_s=0,
        solid_radial_diffusivity_m2_s=0,
    )
    a = solve_axisymmetric_shaft(c)
    exact = 0.1 * 100 * 2 * np.pi * c.radius_m * c.length_m * (780 - c.wall_ambient_k)
    assert a.cumulative_wall_heat_j[-1] == pytest.approx(exact)
    np.testing.assert_allclose(a.solid_temperature_k[-1, :, :-1], 780)
    assert np.all(a.solid_temperature_k[-1, :, -1] < 780)
    assert np.max(np.abs(a.relative_residual)) < 1e-12


def test_radial_mesh_and_species_energy_balance():
    c = AxisymmetricShaftConfig(
        cells=12,
        radial_cells=4,
        duration_s=20,
        snapshots=4,
        wall_h_w_m2_k=80,
        solid_radial_diffusivity_m2_s=0.001,
    )
    a = solve_axisymmetric_shaft(c)
    assert a.state.shape == (4, 12, 4, 9)
    assert np.all(a.r_m > a.r_edges_m[:-1]) and np.all(a.r_m < a.r_edges_m[1:])
    assert np.max(np.abs(a.relative_residual)) < 1e-11
    assert a.cumulative_wall_heat_j[-1] > 0
    assert np.all(a.solid_temperature_k[-1, :, 0] > a.solid_temperature_k[-1, :, -1])
    assert a.cumulative_reaction_mol[-1].sum() > 0
    np.testing.assert_allclose(a.gas_mole_fraction.sum(axis=-1), 1)
    assert np.min(a.oxygen_removal_fraction) >= -1e-10
    assert np.max(a.oxygen_removal_fraction) <= 1


def test_archive_independent_tamper(tmp_path):
    from examples.industrial_lpm.axisymmetric_shaft import audit_native_ledger, simulate_native

    g = dict(radius_m=1.2, length_m=6.0)
    o = dict(duration_s=8.0)
    folder = tmp_path / "native"
    _, _, query, target = simulate_native(g, o, folder)
    p = folder / "native_fields.npz"
    assert audit_native_ledger(p, g, o, query, target) < 1e-10
    with np.load(p, allow_pickle=False) as f:
        raw = dict(f)
    raw["cumulative_wall_heat_j"][-1] += 1e8
    np.savez_compressed(p, **raw)
    assert audit_native_ledger(p, g, o, query, target) > 1e-4
    raw["lpm_target"][0, 0] += 1
    np.savez_compressed(p, **raw)
    with pytest.raises(ValueError):
        audit_native_ledger(p, g, o, query, target)


@pytest.mark.parametrize(
    "kw", [{"radial_cells": 1}, {"wall_h_w_m2_k": -1}, {"gas_radial_diffusivity_m2_s": -1}]
)
def test_bad_config(kw):
    with pytest.raises(ValueError):
        AxisymmetricShaftConfig(**kw)
