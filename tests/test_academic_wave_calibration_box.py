from dataclasses import replace

import numpy as np
import pytest

from examples.industrial_lpm.academic_wave_calibration_box import audit_native, simulate_native
from pinneapple_simulation.numerical_solvers.academic_wave_calibration_box import (
    WaveBoxConfig,
    audit,
    solve,
)


def test_zero():
    c = WaveBoxConfig(amplitude=0, secondary=0, initial_velocity=0)
    r = solve(c)
    d = audit(c, r)
    assert np.max(abs(r["history"])) == 0
    assert d["native_energy_drift"] == 0


def test_actual_modes():
    c = WaveBoxConfig()
    d = audit(c, solve(c))
    assert d["continuum_relative_l2"] < 0.08
    assert d["semidiscrete_relative_l2"] < 0.03
    assert d["native_energy_drift"] < 1e-10
    assert d["boundary_relative"] == 0
    assert d["step_residual_relative"] < 1e-10


def test_space_time_orders():
    c = WaveBoxConfig(n=8, cfl=0.3)
    a = audit(c, solve(c))
    b = audit(replace(c, n=16), solve(replace(c, n=16)))
    assert a["space_only_relative_l2"] / b["space_only_relative_l2"] > 3.5
    fine = replace(c, cfl=0.15)
    d = audit(fine, solve(fine))
    assert (
        np.log(a["semidiscrete_relative_l2"] / d["semidiscrete_relative_l2"])
        / np.log(a["dt"] / d["dt"])
        > 1.8
    )


def test_tamper(tmp_path):
    _, _, q, y = simulate_native({}, {}, tmp_path / "one")
    p = tmp_path / "one" / "native_fields.npz"
    audit_native(p, {}, {}, q, y)
    with np.load(p) as a:
        r = dict(a)
    r["energy_history"][0] += 1
    np.savez_compressed(p, **r)
    with pytest.raises(ValueError, match="energy archive mismatch"):
        audit_native(p, {}, {}, q, y)
