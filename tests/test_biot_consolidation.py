"""Coupled Biot mechanics, independent Terzaghi limit and native ledger."""

from __future__ import annotations

import numpy as np
import pytest

from pinneapple_simulation.oilfield.biot_consolidation import (
    BiotConfig,
    BiotSchedule,
    solve_biot,
    terzaghi_excess_pressure,
)


def test_layered_depletion_recovery_force_mass_and_rebound():
    c = BiotConfig()
    r = solve_biot(c)
    d = r.diagnostics(c)
    assert d["max_relative_fluid_content_residual"] < 1e-9
    assert d["max_relative_force_balance_residual"] < 1e-10
    assert np.all(r.darcy_flux_faces_m_s[:, 0] == 0)
    assert r.darcy_flux_faces_m_s[:, -1].max() > 0
    assert r.darcy_flux_faces_m_s[:, -1].min() < 0
    assert d["maximum_compaction_m"] > 0
    assert d["final_compaction_m"] < d["maximum_compaction_m"]
    assert np.allclose(r.displacement_faces_m[:, 0], 0.0)


def test_homogeneous_terzaghi_limit_with_refinement():
    H = 20.0
    M = 2e9
    alpha = 1.0
    S = 1e-14
    k = 1e-15
    mu = 0.001
    L = 1e6
    p0 = alpha * L / (M * S + alpha * alpha)
    D = k / mu / (S + alpha * alpha / M)
    end = 0.2 * H * H / D

    def run(cells, steps):
        c = BiotConfig(
            thickness_m=H,
            lower_fraction=0.5,
            lower_modulus_pa=M,
            upper_modulus_pa=M,
            lower_biot=alpha,
            upper_biot=alpha,
            lower_storage_per_pa=S,
            upper_storage_per_pa=S,
            lower_permeability_m2=k,
            upper_permeability_m2=k,
            fluid_viscosity_pa_s=mu,
            cells_per_layer=cells,
        )
        t = np.linspace(0, end, steps + 1)
        r = solve_biot(
            c,
            schedule=BiotSchedule(t, np.zeros(len(t)), np.full(len(t), L)),
            initial_pressure_increment_pa=p0,
        )
        exact = terzaghi_excess_pressure(c.centres_m, end, H, D, p0)
        err = np.linalg.norm(r.pressure_increment_pa[-1] - exact) / np.linalg.norm(exact)
        return c, r, err, exact

    coarse = run(16, 80)
    fine = run(32, 160)
    assert fine[2] < coarse[2] and fine[2] < 0.01
    expected = np.sum((alpha * fine[3] - L) / M * fine[0].dz_m)
    assert fine[1].displacement_faces_m[-1, -1] == pytest.approx(expected, rel=0.012)


def test_uniform_undrained_initial_state_limiting_solution():
    c = BiotConfig(
        lower_modulus_pa=2e9,
        upper_modulus_pa=2e9,
        lower_biot=0.8,
        upper_biot=0.8,
        lower_storage_per_pa=1e-10,
        upper_storage_per_pa=1e-10,
    )
    L = 1e6
    p0 = c.lower_biot * L / (c.lower_modulus_pa * c.lower_storage_per_pa + c.lower_biot**2)
    t = np.linspace(0, 1e5, 31)
    # Constant load and boundary matching the undrained initial pressure:
    # no gradient / flux, and no subsequent evolution.
    r = solve_biot(
        c,
        schedule=BiotSchedule(t, np.full(len(t), p0), np.full(len(t), L)),
        initial_pressure_increment_pa=p0,
    )
    assert np.allclose(r.pressure_increment_pa, p0)
    assert np.max(abs(r.darcy_flux_faces_m_s)) < 1e-14
    assert np.max(abs(r.fluid_content_increment)) < 1e-12


def test_native_archive_and_tamper(tmp_path):
    from examples.industrial_lpm.biot_consolidation import audit_native, simulate_native

    _, q, t = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native" / "native_fields.npz"
    assert max(audit_native(p, {}, {}, q, t)) < 1e-9
    with np.load(p, allow_pickle=False) as a:
        changed = {k: a[k] for k in a.files}
    changed["cumulative_top_outflow_m3"] = changed["cumulative_top_outflow_m3"].copy()
    changed["cumulative_top_outflow_m3"][-1] += 0.1
    np.savez_compressed(tmp_path / "tampered.npz", **changed)
    with pytest.raises(ValueError, match="cumulative fluid ledger"):
        audit_native(tmp_path / "tampered.npz", {}, {}, q, t)
