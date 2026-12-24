"""Independent physical limiting cases, discretization and native tamper tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.metallurgy import RefractoryConfig, solve_refractory_life
from pinneapple_simulation.metallurgy.refractory_life import radial_edges


def small(**kwargs):
    return replace(
        RefractoryConfig(working_cells=6, backing_cells=4, duration_s=1200.0, max_step_s=10.0),
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"working_cells": 1},
        {"working_thickness_m": 0},
        {"hot_film_w_m2_k": -1},
        {"chemical_activity": -1},
        {"threshold_remaining_fraction": 1},
        {"duration_s": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        small(**kwargs)


def test_public_api():
    import pinneapple as pp

    assert pp.metallurgy.solve_refractory_life is solve_refractory_life
    assert pp.metallurgy.RefractoryConfig is RefractoryConfig


def test_exact_uniform_temperature_constant_abrasion():
    # At equal bath/solid/ambient temperature, thermal flux is exactly zero.
    # Only analytical annular swept volume (and its sensible enthalpy) leaves.
    c = small(
        hot_mean_k=1000.0,
        hot_amplitude_k=0.0,
        cold_bulk_k=1000.0,
        initial_temperature_k=1000.0,
        corrosion_at_ref_m_s=0.0,
        abrasion_rate_m_s=1e-6,
        abrasion_index=1.25,
        duration_s=9000.0,
        threshold_remaining_fraction=0.95,
    )
    r = solve_refractory_life(c)
    expected_r = c.initial_inner_radius_m + r.time_s * 1.25e-6
    np.testing.assert_allclose(r.inner_radius_m, expected_r, rtol=0, atol=1e-11)
    np.testing.assert_allclose(r.temperature_k, 1000.0, rtol=0, atol=1e-8)
    swept = np.pi * c.height_m * (expected_r[-1] ** 2 - c.initial_inner_radius_m**2)
    assert r.step_removed_volume_m3.sum() == pytest.approx(swept, rel=1e-10)
    assert r.cumulative_removed_energy_j[-1] == pytest.approx(
        swept * c.working_capacity_j_m3_k * 1000.0, rel=1e-10
    )
    assert r.threshold_time_s == pytest.approx(0.05 * c.working_thickness_m / 1.25e-6, rel=1e-9)
    assert not r.diagnostics()["right_censored"]
    assert np.max(np.abs(r.relative_energy_residual)) < 1e-10


def test_right_censor_and_no_wear():
    c = small(corrosion_at_ref_m_s=0.0, abrasion_rate_m_s=0.0)
    r = solve_refractory_life(c)
    assert r.threshold_time_s is None
    assert r.diagnostics()["right_censored"]
    assert r.diagnostics()["observed_until_s"] == pytest.approx(c.duration_s)
    assert np.all(r.recession_m == 0.0) and np.all(r.step_removed_volume_m3 == 0.0)


def test_analytic_multilayer_radial_steady_limit():
    c = small(
        working_thickness_m=0.04,
        backing_thickness_m=0.03,
        initial_temperature_k=700.0,
        hot_mean_k=1200.0,
        hot_amplitude_k=0.0,
        cold_bulk_k=500.0,
        corrosion_at_ref_m_s=0.0,
        abrasion_rate_m_s=0.0,
        duration_s=18000.0,
    )
    r = solve_refractory_life(c)
    ri, rm, ro = c.initial_inner_radius_m, c.interface_m, c.outer_radius_m
    A = 2 * np.pi * c.height_m
    resistance = (
        1 / (A * ri * c.hot_film_w_m2_k)
        + np.log(rm / ri) / (A * c.working_k_w_m_k)
        + np.log(ro / rm) / (A * c.backing_k_w_m_k)
        + 1 / (A * ro * c.cold_film_w_m2_k)
    )
    q = (c.hot_mean_k - c.cold_bulk_k) / resistance
    edges = radial_edges(c, ri)
    mid = (edges[1:] + edges[:-1]) / 2
    analytical = c.hot_mean_k - q * (
        1 / (A * ri * c.hot_film_w_m2_k)
        + np.log(np.minimum(mid, rm) / ri) / (A * c.working_k_w_m_k)
        + np.log(np.maximum(mid, rm) / rm) / (A * c.backing_k_w_m_k)
    )
    np.testing.assert_allclose(r.temperature_k[-1], analytical, rtol=0, atol=0.15)
    np.testing.assert_allclose(r.step_boundary_power_w[-1], q, rtol=2e-3)


def test_independent_energy_material_balance_with_cyclic_exposure():
    c = small(duration_s=6000.0)
    r = solve_refractory_life(c)
    radii = np.concatenate(
        (
            r.inner_radius_m[:, None]
            + (c.interface_m - r.inner_radius_m[:, None])
            * np.linspace(0.0, 1.0, c.working_cells + 1),
            np.broadcast_to(
                np.linspace(c.interface_m, c.outer_radius_m, c.backing_cells + 1)[1:],
                (len(r.time_s), c.backing_cells),
            ),
        ),
        axis=1,
    )
    vol = np.pi * c.height_m * np.diff(radii**2, axis=1)
    caps = np.r_[
        np.full(c.working_cells, c.working_capacity_j_m3_k),
        np.full(c.backing_cells, c.backing_capacity_j_m3_k),
    ]
    energy = (r.temperature_k * vol * caps).sum(axis=1)
    E_final = (
        energy[0]
        + np.diff(r.time_s) @ (r.step_boundary_power_w[:, 0] - r.step_boundary_power_w[:, 1])
        - r.step_removed_energy_j.sum()
    )
    assert energy[-1] == pytest.approx(E_final, rel=1e-11)
    assert r.recession_m[-1] > 0 and np.all(np.diff(r.recession_m) >= 0)
    assert r.step_removed_volume_m3.sum() == pytest.approx(vol[0].sum() - vol[-1].sum(), abs=1e-12)
    assert np.all(r.step_wear_rate_m_s >= 0.0)


def test_time_refinement():
    c = small(duration_s=800.0)
    runs = [solve_refractory_life(replace(c, max_step_s=dt)) for dt in (10.0, 5.0, 1.25)]
    error = [np.linalg.norm(r.temperature_k[-1] - runs[-1].temperature_k[-1]) for r in runs[:2]]
    assert 0 < error[1] < error[0]


def test_spatial_refinement():
    c = small(duration_s=2000.0, max_step_s=0.5, corrosion_at_ref_m_s=0.0, abrasion_rate_m_s=0.0)
    runs = [solve_refractory_life(replace(c, working_cells=n, backing_cells=n)) for n in (4, 8, 16)]
    reference = runs[-1].temperature_k[-1]
    edges = radial_edges(runs[-1].config, c.initial_inner_radius_m)
    rad_weight = np.diff(edges**2)
    errors = []
    for r in runs[:2]:
        n = r.config.working_cells
        block = 16 // n
        ref = (reference * rad_weight).reshape(2 * n, block).sum(axis=1) / rad_weight.reshape(
            2 * n, block
        ).sum(axis=1)
        errors.append(np.linalg.norm(r.temperature_k[-1] - ref) / np.sqrt(2 * n))
    assert 0 < errors[1] < errors[0]


def test_native_audit_and_tamper(tmp_path):
    from examples.industrial_lpm.refractory_life import audit_native_ledger, native_fields

    g = {"initial_inner_radius_m": 1.5, "working_thickness_m": 0.14, "backing_thickness_m": 0.09}
    o = {"duration_s": 300.0}
    _, q, t = native_fields(g, o, tmp_path / "case")
    path = tmp_path / "case/native_fields.npz"
    assert audit_native_ledger(path, g, o, q, t) < 1e-9
    with np.load(path, allow_pickle=False) as d:
        archive = dict(d)
    archive["step_removed_energy_j"][-1] += 100.0
    np.savez_compressed(path, **archive)
    with pytest.raises(ValueError, match="recurrence"):
        audit_native_ledger(path, g, o, q, t)
    archive["step_removed_energy_j"][-1] -= 100.0
    archive["threshold_observed"] = np.array(True)
    np.savez_compressed(path, **archive)
    with pytest.raises(ValueError, match="threshold"):
        audit_native_ledger(path, g, o, q, t)
    assert (tmp_path / "case/final_geometry/surface.obj").is_file()
