"""Independent EOS, conservative limiting cases, refinement and archive tests."""

from dataclasses import replace

import numpy as np
import pytest

from pinneapple_simulation.oilfield import FlowAssuranceConfig, solve_flow_assurance
from pinneapple_simulation.oilfield.transient_flow_assurance import conserved, primitive


def small(**kwargs):
    return replace(
        FlowAssuranceConfig(cells=12, length_m=80.0, duration_s=5.0, snapshots=11), **kwargs
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cells": 1},
        {"initial_gas_fraction": 1.1},
        {"cfl": 0},
        {"darcy_friction": -0.01},
        {"incline_sine": 0.8},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        small(**kwargs)


def test_eos_inversion_and_acoustic_limit():
    c = small()
    p = np.array([4e6, 5e6, 6e6, 5.5e6])
    alpha = np.array([0.0, 0.25, 0.65, 1.0])
    v = np.array([1.0, -1.0, 2.0, 0.1])
    U = conserved(c, p, alpha, v)
    p2, a2, v2, cs = primitive(c, U)
    np.testing.assert_allclose(p2, p, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(a2, alpha, atol=1e-12)
    np.testing.assert_allclose(v2, v, atol=1e-12)
    assert cs[0] == pytest.approx(c.liquid_sound_speed_m_s)
    assert cs[-1] == pytest.approx(c.gas_isothermal_speed_m_s)
    pert = U[1:3].copy()
    pert[:, :2] *= 1 + 1e-6
    pp, _, _, _ = primitive(c, pert)
    numeric = (pp - p[1:3]) / (1e-6 * U[1:3, :2].sum(axis=1))
    np.testing.assert_allclose(numeric, cs[1:3] ** 2, rtol=1e-5)


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_uniform_steady_limit(fraction):
    c = small(
        initial_gas_fraction=fraction,
        gas_fraction_pulse=0.0,
        inlet_head_pa=0.0,
        inlet_pulse_pa=0.0,
        outlet_pulse_pa=0.0,
        incline_sine=0.0,
        darcy_friction=0.0,
    )
    r = solve_flow_assurance(c)
    np.testing.assert_allclose(r.pressure_pa, c.reference_pressure_pa, rtol=1e-10, atol=1e-5)
    np.testing.assert_allclose(r.gas_fraction, fraction, rtol=0, atol=1e-10)
    np.testing.assert_allclose(r.velocity_m_s, c.initial_velocity_m_s, rtol=1e-10, atol=1e-9)


def test_uniform_analytic_friction_substep():
    c = small(
        initial_gas_fraction=0.3,
        gas_fraction_pulse=0.0,
        inlet_head_pa=0.0,
        inlet_pulse_pa=0.0,
        outlet_pulse_pa=0.0,
        incline_sine=0.0,
    )
    r = solve_flow_assurance(c)
    expected = c.initial_velocity_m_s / (
        1 + c.darcy_friction * c.initial_velocity_m_s * r.time_s / (2 * c.diameter_m)
    )
    np.testing.assert_allclose(
        r.velocity_m_s,
        np.broadcast_to(expected[:, None], r.velocity_m_s.shape),
        rtol=1e-9,
        atol=1e-8,
    )
    assert np.all(r.step_friction_dissipation_j >= -1e-10)


def test_independent_mass_and_momentum_balance():
    c = small()
    r = solve_flow_assurance(c)
    dt = np.diff(r.step_time_s)
    vol = c.area_m2 * c.dx_m
    change = vol * (r.state[-1] - r.state[0]).sum(axis=0)
    boundary = c.area_m2 * np.sum(
        dt[:, None] * (r.step_boundary_flux[:, 0] - r.step_boundary_flux[:, 1]), axis=0
    )
    source = np.array(
        [0.0, 0.0, r.step_gravity_impulse_ns.sum() + r.step_friction_impulse_ns.sum()]
    )
    np.testing.assert_allclose(change, boundary + source, rtol=1e-8, atol=1e-6)
    assert np.abs(r.relative_residual).max() < 1e-9
    assert np.all((r.gas_fraction >= 0) & (r.gas_fraction <= 1))


def test_temporal_refinement():
    c = small(max_step_s=0.02)
    runs = [solve_flow_assurance(replace(c, max_step_s=h)) for h in (0.02, 0.01, 0.0025)]
    errors = [np.linalg.norm(r.pressure_pa[-1] - runs[-1].pressure_pa[-1]) for r in runs[:2]]
    assert 0 < errors[1] < errors[0]


def test_spatial_refinement():
    c = small(duration_s=3.0, max_step_s=0.01)
    runs = [solve_flow_assurance(replace(c, cells=n)) for n in (12, 24, 48)]
    ref = runs[-1].pressure_pa[-1]
    errors = [
        np.sqrt(np.mean((r.pressure_pa[-1] - ref.reshape(r.config.cells, -1).mean(axis=1)) ** 2))
        for r in runs[:2]
    ]
    assert 0 < errors[1] < errors[0]


def test_native_archive_tamper(tmp_path):
    from examples.industrial_lpm.transient_flow_assurance import audit_native, native_fields

    g = {"length_m": 80.0, "diameter_m": 0.18, "incline_sine": 0.018}
    o = {"duration_s": 2.0, "cells": 12, "snapshots": 11}
    _, _, q, t = native_fields(g, o, tmp_path / "case")
    path = tmp_path / "case/native_fields.npz"
    assert audit_native(path, g, o, q, t) < 1e-9
    with np.load(path, allow_pickle=False) as d:
        a = dict(d)
    a["step_boundary_flux"][0, 0, 0] += 0.1
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="flux"):
        audit_native(path, g, o, q, t)
    a["step_boundary_flux"][0, 0, 0] -= 0.1
    a["step_friction_impulse_ns"][-1] += 10.0
    np.savez_compressed(path, **a)
    with pytest.raises(ValueError, match="impulse"):
        audit_native(path, g, o, q, t)
