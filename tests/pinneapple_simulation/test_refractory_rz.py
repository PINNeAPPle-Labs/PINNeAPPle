from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.refractory_rz import archive_fields, audit_config
from pinneapple_simulation.metallurgy.refractory_life import RefractoryConfig, solve_refractory_life
from pinneapple_simulation.metallurgy.refractory_rz import (
    RefractoryRZConfig,
    axial_overlap,
    moving_edges,
    solve_refractory_rz,
)


def test_uniform_limit_legacy_radial():
    a = RefractoryConfig(duration_s=500, max_step_s=2, working_cells=5, backing_cells=3)
    b = RefractoryRZConfig(**vars(a), axial_cells=4, slag_extra_k=0, slag_activity_gain=0)
    old, new = solve_refractory_life(a), solve_refractory_rz(b)
    np.testing.assert_allclose(new.time_s, old.time_s)
    np.testing.assert_allclose(
        new.temperature_k,
        np.broadcast_to(old.temperature_k[:, None, :], new.temperature_k.shape),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        new.inner_radius_m,
        np.broadcast_to(old.inner_radius_m[:, None], new.inner_radius_m.shape),
        rtol=1e-12,
    )
    assert np.max(abs(new.step_axial_power_w)) < 1e-6


def test_actual_nonmatching_overlap():
    c = RefractoryRZConfig(axial_cells=3, working_cells=4, backing_cells=2)
    inner = np.array([1.5, 1.52, 1.55])
    edges = moving_edges(c, inner)
    overlap = axial_overlap(c, edges)
    for i in range(2):
        assert overlap[i].sum() == pytest.approx(
            np.pi * (c.outer_radius_m**2 - max(inner[i : i + 2]) ** 2)
        )
    # Cross-layer mixing is not allowed; the shared working/backing interface remains fixed.
    assert np.max(overlap[:, : c.working_cells, c.working_cells :]) == 0
    assert np.max(overlap[:, c.working_cells :, : c.working_cells]) == 0
    assert np.any(np.triu(overlap[0], 1) > 0) or np.any(np.tril(overlap[0], -1) > 0)


def test_analytic_nonuniform_constant_wear_and_censor():
    c = RefractoryRZConfig(
        axial_cells=5,
        working_cells=5,
        backing_cells=3,
        duration_s=1000,
        activation_j_mol=0,
        corrosion_at_ref_m_s=1e-5,
        slag_extra_k=0,
        slag_activity_gain=1,
        abrasion_rate_m_s=0,
        threshold_remaining_fraction=0.9,
    )
    a = solve_refractory_rz(c)
    z = (np.arange(c.axial_cells) + 0.5) / c.axial_cells
    speed = (
        c.corrosion_at_ref_m_s
        * c.chemical_activity
        * (1 + np.exp(-0.5 * ((z - c.slag_center_fraction) / c.slag_sigma_fraction) ** 2))
    )
    np.testing.assert_allclose(a.recession_m[-1], speed * c.duration_s, rtol=1e-9)
    exact = c.working_thickness_m * (1 - c.threshold_remaining_fraction) / speed
    np.testing.assert_array_equal(a.threshold_observed, exact <= c.duration_s)
    np.testing.assert_allclose(
        a.threshold_observation_time_s, np.minimum(exact, c.duration_s), rtol=1e-9
    )
    exact_volume = (
        np.pi
        * c.height_m
        / c.axial_cells
        * np.sum(
            (c.initial_inner_radius_m + speed * c.duration_s) ** 2 - c.initial_inner_radius_m**2
        )
    )
    assert a.step_removed_volume_m3.sum() == pytest.approx(exact_volume)
    assert a.threshold_observed.any() and not a.threshold_observed.all()


def test_independent_ledger_and_tamper(tmp_path):
    c = RefractoryRZConfig(
        axial_cells=4, working_cells=4, backing_cells=2, duration_s=600, max_step_s=5
    )
    a = solve_refractory_rz(c)
    assert np.max(abs(a.step_axial_power_w)) > 0
    assert np.max(abs(a.relative_energy_residual)) < 1e-11
    np.testing.assert_allclose(a.cumulative_axial_net_in_j.sum(axis=1), 0, atol=1e-6)
    p = tmp_path / "native.npz"
    q, y = archive_fields(a, p)
    assert audit_config(p, c, q, y) < 1e-10
    with np.load(p, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["step_axial_power_w"][2, 0] += 100
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_config(p, c, q, y)
    archive_fields(a, p)
    with np.load(p, allow_pickle=False) as d:
        arrays = dict(d)
    arrays["step_removed_energy_j"][2, 0] += 1000
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError):
        audit_config(p, c, q, y)


def test_invalid_exposure():
    for args in (dict(axial_cells=1), dict(slag_extra_k=700), dict(slag_sigma_fraction=0.001)):
        with pytest.raises(ValueError):
            replace(RefractoryRZConfig(), **args)
