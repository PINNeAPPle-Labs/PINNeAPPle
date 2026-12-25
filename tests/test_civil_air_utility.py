from dataclasses import replace

import pytest

from examples.industrial_lpm.civil_air_utility import (
    audit_native,
    prediction_gates,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_air_utility import (
    AirUtilityConfig,
    audit,
    mesh,
    solve,
)


def test_native_balances():
    c = AirUtilityConfig()
    r = solve(c)
    d = audit(c, r)
    assert d["mass_relative"] < 1e-10 and d["gas_energy_relative"] < 1e-7
    assert d["wall_energy_relative"] < 1e-7 and d["system_energy_relative"] < 1e-8
    assert d["shaft_work_j"] > d["aftercooler_heat_j"] > 0
    assert d["max_pressure_pa"] < 2.6e5


def test_insulated_blowdown_convergence():
    c = AirUtilityConfig(
        initial_pa=180000.0,
        inlet_kg_s=0.0,
        demand_kg_s=0.0005,
        inner_h_w_m2_k=0.0,
        outer_h_w_m2_k=0.0,
        cooler_ua_w_k=0.0,
        steps=20,
    )
    a = audit(c, solve(c, blowdown=True), blowdown=True)
    fine = replace(c, steps=80)
    b = audit(fine, solve(fine, blowdown=True), blowdown=True)
    assert b["blowdown_pressure_relative"] < a["blowdown_pressure_relative"] / 10
    assert b["blowdown_pressure_relative"] < 1e-5


def test_archive_and_prediction_tamper(tmp_path):
    c = AirUtilityConfig(steps=20)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    assert (
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)[
            "system_energy_relative"
        ]
        < 1e-7
    )
    assert prediction_gates(c, q, y)["system_energy_relative"] < 1e-7
    bad = y.copy()
    bad[:, 3] *= 1.2
    assert prediction_gates(c, q, bad)["eos_relative"] > 0.05
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, bad, config=c)


def test_flux_replay_and_scope():
    c = AirUtilityConfig(steps=20)
    r = solve(c)
    r["midpoint_flux"][5, 2] += 1.0
    with pytest.raises(ValueError):
        audit(c, r)
    with pytest.raises(ValueError):
        mesh(replace(c, initial_pa=5e5))
