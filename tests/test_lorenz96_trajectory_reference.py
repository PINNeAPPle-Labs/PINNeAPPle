"""Mathematical reference and disjoint forecast checks."""
from itertools import pairwise

import numpy as np

from pinneapple_systems.time_series.forecast_lab.lorenz96_reference import (
    DT,
    HORIZONS,
    LAGS,
    F,
    K,
    generate,
    integrate,
    rhs,
    study,
    windows,
)
from pinneapple_systems.time_series.synthetic import lorenz96_rhs


def test_legacy_cyclic_rhs():
    x = np.random.default_rng(11).normal(size=(3, K))
    np.testing.assert_allclose(rhs(0, x), lorenz96_rhs(x))
    np.testing.assert_allclose(rhs(0, np.full(K, F)), 0)


def test_independent_short_time_convergence():
    result = study()
    e = list(result["short_time_relative_l2"].values())
    assert all(x > y for x, y in pairwise(e))
    assert 3.4 < np.log2(e[-2]/e[-1]) < 4.5
    assert result["quadratic_identity_max_abs"] < 1e-10
    assert result["equilibrium_error"] < 1e-10


def test_equilibrium_constant():
    np.testing.assert_allclose(integrate(np.full(K, F), np.arange(21)*DT), F)


def test_trajectory_group_and_causal_target():
    data = generate(n=90)
    assert data["state"].shape == (20, 90, K)
    np.testing.assert_allclose(data["noise_scale"], 0.1 * data["state"][:12].reshape(-1, K).std(axis=0))
    assert not set(data["train"]) & set(data["locked"])
    assert not set(data["dev"]) & set(data["locked"])
    x, y, origin = windows(data["obs"], data["locked"])
    g, t = origin[0]
    np.testing.assert_array_equal(x[0], data["obs"][g, t-LAGS+1:t+1].ravel())
    np.testing.assert_array_equal(y[0], data["obs"][g, t+np.asarray(HORIZONS), 0])
