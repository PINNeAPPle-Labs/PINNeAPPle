"""Conservative classroom passive scalar independent controls."""

import numpy as np
import pytest

from examples.industrial_lpm.civil_passive_dye_reference import solve, study


def test_mass_and_bounds():
    r = solve([0.12, 0.008, 1.2, 0.6])
    assert r["mass_error"] < 1e-12
    assert r["div_error"] < 1e-10
    assert r["variance_increase"] < 1e-12
    assert 0 <= r["minimum"] < r["maximum"] <= 1


def test_independent_diffusion():
    s = study()
    err = np.array([row["rmse"] for row in s["diffusion_control"]])
    assert np.all(err[1:] < err[:-1])


def test_fail_closed():
    with pytest.raises(ValueError):
        solve([0.1, 0, 1, 0.5])
