from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.civil_rotor_pad_thermal import (
    audit_native,
    prediction_gates,
    simulate_native,
)
from pinneapple_simulation.numerical_solvers.civil_rotor_pad_thermal import (
    CivilBrakeConfig,
    audit,
    solve,
)


def test_native_contact_volume_energy():
    c = CivilBrakeConfig(nt=100, ntheta=12)
    r = solve(c)
    d = audit(c, r)
    assert d["rotor_volume_relative"] < 1e-10
    assert d["pad_volume_relative"] < 1e-10
    assert d["contact_area_relative"] < 1e-10
    assert d["source_energy_relative"] < 1e-10
    assert d["global_energy_relative"] < 1e-8
    assert d["local_power_relative"] < 1e-8
    assert d["rotor_max_k"] > c.ambient_k


def test_uniform_insulated_analytic_and_rotor_rotation():
    c = CivilBrakeConfig(cooling_h=0, nt=100, ntheta=12)
    r = solve(c, uniform_source=True)
    d = audit(c, r, uniform_source=True)
    assert d["uniform_analytic_max_error_k"] < 1e-8
    assert d["ambient_heat_j"] == 0
    stopped = replace(c, angular_speed_rad_s=0.0)
    s = solve(stopped)
    running = solve(c)
    assert np.max(abs(s["temperature_rise_k"] - running["temperature_rise_k"])) > 1.0
    assert audit(c, running)["global_energy_relative"] < 1e-8


def test_archive_and_prediction_tamper(tmp_path):
    c = CivilBrakeConfig(nt=40, ntheta=12)
    _, _, q, y = simulate_native({}, {}, tmp_path / "case", config=c)
    assert (
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, y, config=c)[
            "global_energy_relative"
        ]
        < 1e-8
    )
    assert prediction_gates(c, q, y)["energy_relative"] < 1e-8
    ybad = y.copy()
    ybad[:, 1] += 10
    assert prediction_gates(c, q, ybad)["energy_relative"] > 0.05
    with pytest.raises(ValueError):
        audit_native(tmp_path / "case" / "native_fields.npz", {}, {}, q, ybad, config=c)


def test_invalid_native_and_scope():
    c = CivilBrakeConfig(nt=40, ntheta=12)
    r = solve(c)
    r["temperature_rise_k"][2, 10] += 5
    with pytest.raises(ValueError):
        audit(c, r)
    with pytest.raises(ValueError):
        solve(replace(c, angular_speed_rad_s=1000.0))
