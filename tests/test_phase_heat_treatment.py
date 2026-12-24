"""Independent binary optimum, mass closure, native heat and campaign tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from pinneapple_simulation.metallurgy.phase_heat_treatment import (
    BinaryGibbs,
    HeatTreatmentConfig,
    solve_heat_treatment,
)


@pytest.mark.parametrize("temperature", [650.0, 900.0, 1150.0])
@pytest.mark.parametrize("bulk", [0.05, 0.22, 0.4, 0.7, 0.95])
def test_global_equilibrium_against_independent_fraction_minimizer(temperature, bulk):
    model = BinaryGibbs()
    f, xa, xb, G = model.equilibrium(temperature, bulk)

    # Independently minimize over phase fraction, then partition with analytic
    # constrained quadratic at fixed fraction. Compare endpoint candidates too.
    def objective(frac):
        a, b, _ = model.constrained_partition(temperature, bulk, frac)
        ga, gb = model.energies(temperature, a)[0], model.energies(temperature, b)[1]
        return (1 - frac) * ga + frac * gb

    res = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-13})
    optimum = min(res.fun, objective(0.0), objective(1.0))
    assert G == pytest.approx(optimum, abs=1e-7)
    assert (1 - f) * xa + f * xb == pytest.approx(bulk)


def test_tangent_matches_chemical_potential_and_intercept():
    m = BinaryGibbs()
    a, b, slope = m.tie_line(np.array([650.0, 900.0, 1150.0]))
    assert np.allclose(m.curvature_j_mol * (a - m.alpha_minimum), slope)
    assert np.allclose(m.curvature_j_mol * (b - m.beta_minimum), slope)
    assert np.allclose(
        m.energies([650.0, 900.0, 1150.0], a)[0] - slope * a,
        m.energies([650.0, 900.0, 1150.0], b)[1] - slope * b,
    )
    with pytest.raises(ValueError):
        BinaryGibbs(entropy_j_mol_k=100.0)


def test_native_heat_treatment_balance_bounds_and_refinement():
    c = HeatTreatmentConfig()
    r = solve_heat_treatment(c)
    d = r.diagnostics(c)
    assert d["max_composition_residual"] < 1e-12
    assert d["max_relative_sensible_energy_residual"] < 1e-9
    assert d["min_gibbs_excess_j_mol"] >= -1e-8
    assert r.beta_fraction.max() > r.beta_fraction[0].max()
    assert r.temperature_k.max() <= c.peak_furnace_k
    assert r.beta_fraction.min() >= 0 and r.beta_fraction.max() <= 1
    fine = solve_heat_treatment(HeatTreatmentConfig(cells=48, steps_per_stage=160))
    assert abs(fine.temperature_k[-1].mean() - r.temperature_k[-1].mean()) < 5.0
    assert abs(fine.beta_fraction[-1].mean() - r.beta_fraction[-1].mean()) < 0.015


def test_native_case_ledger_and_tamper(tmp_path):
    from examples.industrial_lpm.phase_heat_treatment import audit_native, simulate_native

    c = HeatTreatmentConfig()
    g = {k: getattr(c, k) for k in ("half_thickness_m", "width_m", "length_m")}
    o = {"bulk_b_mole_fraction": c.bulk_b_mole_fraction}
    _, q, y = simulate_native(g, o, tmp_path / "native")
    p = tmp_path / "native" / "native_fields.npz"
    mass, heat, gap, kinetic = audit_native(p, g, o, q, y)
    assert mass < 1e-12 and heat < 1e-9 and gap >= -1e-8 and kinetic < 1e-12
    corrupted = y.copy()
    corrupted[0, 2] += 0.1
    with pytest.raises(ValueError, match="target/query"):
        audit_native(p, g, o, q, corrupted)
