from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.deposited_welding import active_mesh, archive_fields, audit_config
from pinneapple_simulation.metallurgy.deposited_welding import (
    DepositedWeldingConfig,
    activation_times,
    deposited_axes,
    enthalpy,
    fibre_basis,
    fibre_step,
    phase,
    solve_deposited_welding,
    temperature,
)


def test_latent_law_inverse():
    c = DepositedWeldingConfig()
    t = np.array([300, 1500, 1690, 1725, 1760, 1900])
    np.testing.assert_allclose(temperature(c, enthalpy(c, t)), t)
    np.testing.assert_allclose(phase(c, t), [0, 0, 0, 0.5, 1, 1])


def test_zero_power_ambient_deposition_exact_mass():
    c = DepositedWeldingConfig(
        nx=8,
        ny=8,
        nz=2,
        track_cells=1,
        bead_layers=1,
        cooling_s=3,
        electrical_power_w=0,
        deposition_temperature_k=300,
    )
    r = solve_deposited_welding(c)
    expected = (
        c.density_kg_m3
        * (c.length_m - 2 * c.margin_m)
        * c.passes
        * c.pass_spacing_m
        * c.bead_height_m
    )
    assert r.deposited_mass_kg.sum() == pytest.approx(expected)
    assert r.deposited_energy_j.sum() == pytest.approx(expected * c.cp_j_kg_k * c.ambient_k)
    np.testing.assert_allclose(r.temperature_k, 300.0)
    np.testing.assert_allclose(r.axial_stress_pa, 0, atol=1e-6)
    assert np.max(abs(r.relative_energy_residual)) < 1e-12


def test_activation_schedule_and_geometry():
    c = DepositedWeldingConfig(nx=12, ny=8, nz=3, track_cells=1, bead_layers=1, cooling_s=2)
    axes = deposited_axes(c)
    a = activation_times(c, axes)
    assert np.all(a[:, :, : c.nz] == 0)
    assert np.isinf(a[0, :, c.nz :]).all()
    side = (c.ny - c.passes * c.track_cells) // 2
    assert a[c.end_cells, side, c.nz] == pytest.approx(0.0)
    assert a[-c.end_cells - 1, side + 1, c.nz] == pytest.approx(c.pass_duration_s + c.interpass_s)
    mesh = active_mesh(axes, np.isfinite(a))
    expected = (
        c.length_m * c.width_m * c.thickness_m
        + (c.length_m - 2 * c.margin_m) * c.passes * c.pass_spacing_m * c.bead_height_m
    )
    assert mesh.volumes.sum() == pytest.approx(expected)


def test_melt_and_independent_replay_tamper(tmp_path):
    c = DepositedWeldingConfig(cooling_s=5.0)
    r = solve_deposited_welding(c)
    assert r.peak_liquid_fraction.max() > 0
    assert np.any(r.reset_reference[1:])
    assert r.diagnostics()["max_relative_energy_closure"] < 1e-11
    assert r.diagnostics()["max_normalized_section_resultant"] < 1e-9
    p = tmp_path / "raw.npz"
    q, y = archive_fields(r, p)
    assert max(audit_config(p, c, q, y)) < 1e-9
    with np.load(p, allow_pickle=False) as f:
        data = dict(f)
    data["deposited_energy_j"][0] += 10.0
    np.savez_compressed(p, **data)
    with pytest.raises(ValueError):
        audit_config(p, c, q, y)


def test_uniform_solid_section_expansion():
    c = DepositedWeldingConfig(nx=8, ny=8, nz=2, track_cells=1, bead_layers=1)
    B, A = fibre_basis(c, deposited_axes(c))
    T = np.full((c.nx, len(A)), 800.0)
    solid = np.ones_like(T, dtype=bool)
    zero = np.zeros_like(T)
    sig, ep, acc, free, beta = fibre_step(
        c, B, A, T, solid, solid, zero, zero, zero, np.zeros((c.nx, 3))
    )
    np.testing.assert_allclose(sig, 0, atol=1e-5)
    np.testing.assert_allclose(ep, 0)
    np.testing.assert_allclose(acc, 0)
    np.testing.assert_allclose(beta[:, 0], c.expansion_k_inv * (800 - c.ambient_k))


def test_invalid_tracks():
    with pytest.raises(ValueError):
        replace(DepositedWeldingConfig(), track_cells=7)
