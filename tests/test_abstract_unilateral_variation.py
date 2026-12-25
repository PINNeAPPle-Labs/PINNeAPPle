"""Independent abstract KKT and convergence tests."""

import numpy as np
import pytest

from pinneapple_simulation.numerical_solvers.abstract_unilateral_variation import solve, study


@pytest.mark.parametrize("d", [-0.2, 0, 0.2])
def test_constant_coefficients(d):
    r = solve([2, 3, 0, 0, d])
    assert r["multiplier"] == pytest.approx(max(d, 0) / (1 / 2 + 1 / 3))
    assert np.max(np.abs(r["solution"] - r["exact_u"])) < 1e-12
    assert r["slack"] >= -1e-12
    assert r["stationarity"] < 1e-10
    assert r["complementarity"] < 1e-10
    assert r["energy_error"] < 1e-12


def test_mesh_convergence():
    errors = np.array([r["rmse"] for r in study()])
    assert np.all(np.log2(errors[:-1] / errors[1:]) > 1.95)


def test_invalid():
    with pytest.raises(ValueError):
        solve([1, 1, -1, 0, 0.2])
