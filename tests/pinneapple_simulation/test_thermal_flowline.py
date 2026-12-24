from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.thermal_flowline import audit_native, native_fields
from pinneapple_simulation.oilfield import (
    ThermalFlowlineConfig,
    audit_thermal_flowline,
    solve_thermal_flowline,
)
from pinneapple_simulation.oilfield.thermal_flowline import conserved, geometry, primitive


def test_eos_single_phase_and_mixed():
    c = ThermalFlowlineConfig()
    p = np.array([4e6, 5e6, 6e6])
    a = np.array([0.0, 0.35, 1.0])
    T = np.array([310.0, 320.0, 330.0])
    u = np.array([1.0, 2.0, 3.0])
    U = conserved(c, p, a, u, T)
    pp, aa, uu, TT, cs = primitive(c, U)
    np.testing.assert_allclose(pp, p, rtol=1e-12)
    np.testing.assert_allclose(aa, a, atol=1e-12)
    np.testing.assert_allclose(uu, u)
    np.testing.assert_allclose(TT, T)
    gamma_g = 1 + c.gas_r / c.gas_cv
    gamma_l = 1 + c.liquid_r / c.liquid_cv
    assert cs[-1] == pytest.approx(np.sqrt(gamma_g * c.gas_r * T[-1]), rel=1e-12)
    assert cs[0] == pytest.approx(np.sqrt(gamma_l * (p[0] + c.liquid_pinf_pa) / U[0, 1]), rel=1e-12)


def test_equilibrium_sound_finite_difference():
    c = ThermalFlowlineConfig()
    U = conserved(c, 5e6, 0.35, 0.0, 323.0)
    rho = sum(U[:2])
    # Perturb mass density isentropically to first order, at fixed mass fraction.
    eps = 1e-6
    plus = U.copy()
    minus = U.copy()
    plus[:2] *= 1 + eps
    minus[:2] *= 1 - eps
    plus[3] = (U[3] + 5e6 * eps) * (1 + eps)
    minus[3] = (U[3] - 5e6 * eps) * (1 - eps)
    fd = (primitive(c, plus)[0] - primitive(c, minus)[0]) / (2 * rho * eps)
    assert fd == pytest.approx(primitive(c, U)[4] ** 2, rel=2e-7)


def stationary(**kw):
    c = ThermalFlowlineConfig(
        cells=16,
        duration_s=1.0,
        snapshots=3,
        incline_sine=0,
        initial_velocity_m_s=0,
        inlet_head_pa=0,
        inlet_pulse_pa=0,
        outlet_pulse_pa=0,
        gas_fraction_pulse=0,
        inlet_temperature_pulse_k=0,
        inside_h=0,
        outside_h=0,
    )
    return replace(c, **kw)


def test_variable_area_rest_well_balanced():
    r = solve_thermal_flowline(stationary())
    np.testing.assert_allclose(r.pressure_pa, 5e6, atol=1e-6)
    np.testing.assert_allclose(r.velocity_m_s, 0, atol=1e-12)
    np.testing.assert_allclose(r.temperature_k, 323, atol=1e-9)
    assert max(audit_thermal_flowline(r).values()) < 1e-10


def test_wall_only_analytic_exponential():
    c = stationary(outside_h=25, max_step_s=0.001)
    r = solve_thermal_flowline(c)
    *_, Cw, _, So = geometry(c)
    exact = c.ambient_k + (c.initial_wall_k - c.ambient_k) * np.exp(
        -c.outside_h * So / Cw * c.duration_s
    )
    np.testing.assert_allclose(r.wall_temperature_k[-1], exact, atol=1e-7)
    assert r.step_ambient_heat_j.sum() > 0
    assert r.step_internal_heat_j.sum() == 0


def test_thermal_transients_and_event_alignment():
    c = ThermalFlowlineConfig(cells=24, duration_s=4.0, snapshots=5)
    r = solve_thermal_flowline(c)
    for f in [0.2, 0.25, 0.3, 0.5, 0.55, 0.65, 0.8, 1.0]:
        assert np.any(np.isclose(r.step_time_s, c.duration_s * f, rtol=0, atol=1e-10))
    assert r.step_internal_heat_j.sum() > 0
    assert r.step_ambient_heat_j.sum() > 0
    assert r.step_friction_conversion_j.sum() > 0
    assert r.wall_temperature_k[-1].max() > c.initial_wall_k
    assert max(audit_thermal_flowline(r).values()) < 1e-10


def test_native_archive_and_tamper(tmp_path):
    g = {"cells": 12}
    o = {"duration_s": 1.0, "snapshots": 3}
    _, _, q, t = native_fields(g, o, tmp_path / "native")
    path = tmp_path / "native" / "native_fields.npz"
    assert audit_native(path, g, o, q, t) < 1e-10
    with np.load(path) as f:
        data = dict(f)
    data["step_internal_heat_j"][0] += 1e7
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="conservation"):
        audit_native(path, g, o, q, t)


def test_parameter_and_admissibility_fail_closed():
    with pytest.raises(ValueError):
        ThermalFlowlineConfig(diameter_variation=0.5)
    with pytest.raises(ValueError):
        ThermalFlowlineConfig(initial_gas_fraction=-1.0)
    with pytest.raises(RuntimeError):
        primitive(ThermalFlowlineConfig(), [-1.0, 100.0, 0.0, 1e6])
