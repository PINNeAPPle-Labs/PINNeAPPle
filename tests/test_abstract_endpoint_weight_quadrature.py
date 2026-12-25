"""Independent endpoint-weighted integral controls."""

import numpy as np
import pytest

from examples.industrial_lpm.abstract_endpoint_weight_quadrature import (
    exact_moments,
    integrate,
)


def test_exact_controls():
    assert exact_moments([1]) == pytest.approx(np.pi / 2)
    assert exact_moments([0, 0, 1]) == pytest.approx(np.pi / 8)
    assert exact_moments([0, 0, 0, 0, 1]) == pytest.approx(np.pi / 16)
    assert exact_moments([0, 1, 0, 1]) == 0


def test_weighted_degree_and_convergence():
    c = [2, -0.7, 0.5, 0.3, -0.1, 0.2, 0.5, -0.7, 0.1]
    ref = exact_moments(c)
    err = np.abs(np.array([integrate(c, n) for n in (4, 8, 16, 32, 64)]) - ref)
    assert np.all(np.diff(err[:, 0]) < 0)
    assert err[-1, 1] < 1e-12
    assert np.max(err[1:, 2]) < 1e-12


def test_invalid():
    with pytest.raises(ValueError):
        integrate([1], 0)
    with pytest.raises(ValueError):
        exact_moments([])
