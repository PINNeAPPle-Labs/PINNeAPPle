"""Independent binary flash, conservative component and heat transport tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from pinneapple_simulation.oilfield.compositional_displacement import (
    CompositionalConfig,
    binary_flash,
    solve_compositional,
)


@pytest.mark.parametrize("z", [0.0, 0.05, 0.35, 0.65, 0.9, 1.0])
def test_flash_against_independent_rachford_rice_root(z):
    k1, k2 = 3.0, 0.1
    b, x, y = binary_flash(z, k1, k2)

    def rr(v):
        return z * (k1 - 1) / (1 + v * (k1 - 1)) + (1 - z) * (k2 - 1) / (1 + v * (k2 - 1))

    ref = 0.0 if rr(0) <= 0 else 1.0 if rr(1) >= 0 else brentq(rr, 0, 1)
    assert b == pytest.approx(ref, abs=1e-12)
    assert (1 - b) * x + b * y == pytest.approx(z, abs=1e-12)
    if 0 < b < 1:
        assert y == pytest.approx(k1 * x)
        assert 1 - y == pytest.approx(k2 * (1 - x))


def test_native_displacement_component_and_energy_conservation():
    c = CompositionalConfig()
    r = solve_compositional(c)
    d = r.diagnostics(c)
    assert d["max_relative_co2_residual"] < 1e-10
    assert d["max_relative_sensible_energy_residual"] < 1e-10
    assert d["max_relative_darcy_residual"] < 1e-7
    assert r.co2_mole_fraction[-1, 0] > r.co2_mole_fraction[0, 0]
    assert r.temperature_k[-1, 0] < c.initial_temperature_k
    assert r.vapor_fraction[-1].max() > 0
    assert np.all(np.diff(r.cumulative_out_co2_mol) >= 0)
    assert np.allclose(r.cumulative_in_total_mol, r.cumulative_out_total_mol)


def test_single_phase_constant_rate_front_and_refinement():
    # All compositions below the liquid bubble limit: pure-liquid CO2 tracer
    # with exact sharp plug-flow front in the continuum limit.
    c = CompositionalConfig(
        initial_co2_mole_fraction=0.02,
        injection_co2_mole_fraction=0.08,
        injected_pore_volumes=0.55,
        cells=40,
    )
    coarse = solve_compositional(c)
    fine = solve_compositional(
        CompositionalConfig(
            initial_co2_mole_fraction=0.02,
            injection_co2_mole_fraction=0.08,
            injected_pore_volumes=0.55,
            cells=80,
        )
    )
    assert np.max(coarse.vapor_fraction) == 0

    def exact(x):
        return np.where(x < c.injected_pore_volumes * c.length_m, 0.08, 0.02)

    ec = np.mean(abs(coarse.co2_mole_fraction[-1] - exact(coarse.x_m)))
    ef = np.mean(abs(fine.co2_mole_fraction[-1] - exact(fine.x_m)))
    assert ef < ec
    # Darcy pressure linear for constant liquid viscosity.
    expected = (
        c.outlet_pressure_pa
        + c.darcy_speed_m_s
        * c.liquid_viscosity_pa_s
        * (c.length_m - coarse.x_m)
        / c.permeability_m2
    )
    assert np.allclose(coarse.pressure_pa[-1], expected, rtol=1e-7)


def test_native_archive_and_tamper(tmp_path):
    from examples.industrial_lpm.compositional_displacement import audit_native, simulate_native

    _, q, t = simulate_native({}, {}, tmp_path / "native")
    p = tmp_path / "native" / "native_fields.npz"
    phase, eq, pressure, component, thermal = audit_native(p, {}, {}, q, t)
    assert max(phase, eq, component, thermal) < 1e-9 and pressure < 1e-7
    with np.load(p, allow_pickle=False) as a:
        changed = {k: a[k] for k in a.files}
    changed["cumulative_out_co2_mol"] = changed["cumulative_out_co2_mol"].copy()
    changed["cumulative_out_co2_mol"][-1] += 100.0
    np.savez_compressed(tmp_path / "tampered.npz", **changed)
    with pytest.raises(ValueError, match="cumulative compositional"):
        audit_native(tmp_path / "tampered.npz", {}, {}, q, t)
