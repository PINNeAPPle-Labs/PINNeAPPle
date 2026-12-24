"""Conservative activation, Gaussian, phase inversion, independent audit."""

from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.metallurgy.layerwise_additive import (
    AdditiveConfig,
    gaussian_face_power,
    solve_layerwise_additive,
)


def test_enthalpy_inversion_and_latent_interval():
    c = AdditiveConfig()
    t = np.array([300.0, 1000.0, c.solidus_k, 1650.0, c.liquidus_k, 2500.0])
    assert np.allclose(c.temperature(c.enthalpy(t)), t)
    assert c.liquid(1650.0) == pytest.approx(0.5)
    assert c.enthalpy(c.liquidus_k) - c.enthalpy(c.solidus_k) == pytest.approx(
        c.density_kg_m3
        * (c.heat_capacity_j_kgk * (c.liquidus_k - c.solidus_k) + c.latent_heat_j_kg)
    )


def test_exact_finite_face_gaussian_integral_and_symmetry():
    c = AdditiveConfig()
    q = gaussian_face_power(c, (c.length_m / 2, 0.0))
    assert np.allclose(q, q[::-1, :]) and np.allclose(q, q[:, ::-1])
    edge = gaussian_face_power(c, (0.0, 0.0))
    assert edge.sum() == pytest.approx(q.sum() / 2, rel=1e-8)
    assert q.sum() <= c.absorptivity * c.laser_power_w


def test_uniform_nearly_zero_source_activation_limit():
    c = AdditiveConfig(initial_k=300.0, feed_k=300.0, laser_power_w=1e-10)
    r = solve_layerwise_additive(c)
    assert np.allclose(r.temperature_k[-1], 300.0, atol=1e-8)
    assert np.isnan(r.temperature_k[0, :, :, c.substrate_layers :]).all()
    assert np.all(r.enthalpy_j_m3[0, :, :, c.substrate_layers :] == 0)
    assert r.cumulative_activation_j[-1] == pytest.approx(
        c.layers * c.nx * c.ny * c.volume * c.enthalpy(c.feed_k)
    )
    assert r.diagnostics(c)["max_relative_energy_residual"] < 1e-11


def test_native_mushy_thermal_and_time_refinement():
    c = AdditiveConfig()
    r = solve_layerwise_additive(c)
    assert r.diagnostics(c)["peak_liquid_fraction"] > 0.0
    assert np.all(np.diff(r.active_count) >= 0)
    fine = solve_layerwise_additive(AdditiveConfig(stability_factor=0.375))
    # Temporal sensitivity of peak temperature; not a spatial convergence claim.
    assert abs(np.nanmax(r.temperature_k) - np.nanmax(fine.temperature_k)) < 150.0
    assert (
        fine.diagnostics(AdditiveConfig(stability_factor=0.375))["max_relative_energy_residual"]
        < 1e-11
    )


def test_native_adapter_activation_ledger_and_tamper(tmp_path):
    from examples.industrial_lpm.layerwise_additive import audit_native, simulate_native

    g = {"length_m": 0.01, "width_m": 0.0035, "layer_height_m": 0.0004, "layer_count_code": 2.5}
    _, q, t = simulate_native(g, {}, tmp_path / "case")
    p = tmp_path / "case" / "native_fields.npz"
    closure, step = audit_native(p, g, {}, q, t)
    assert isinstance(step, float)
    assert closure < 1e-10 and step < 1e-9
    with np.load(p, allow_pickle=False) as a:
        changed = {k: a[k] for k in a.files}
    changed["activation_energy_j"] = changed["activation_energy_j"].copy()
    changed["activation_energy_j"][1] += 1.0
    np.savez_compressed(tmp_path / "tamper.npz", **changed)
    with pytest.raises(ValueError, match="activation ledger"):
        audit_native(tmp_path / "tamper.npz", g, {}, q, t)
