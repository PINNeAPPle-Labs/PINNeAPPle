"""Independent mathematical controls and split tests."""
from itertools import pairwise

import numpy as np
import pytest

from pinneapple_systems.time_series.forecast_lab.ou_reference import (
    DT,
    HORIZONS,
    conditional_mean,
    exact_path,
    generate,
    study,
    transition,
    windows,
)
from pinneapple_systems.time_series.synthetic import ornstein_uhlenbeck


def test_legacy_exact_sampling():
    original = ornstein_uhlenbeck(n=120, seed=7, noise=0)
    np.testing.assert_allclose(exact_path(120, np.random.default_rng(7)), original.state[:, 0], atol=1e-15)


def test_transition_and_coupled_reference():
    phi, v = transition(DT)
    assert phi == pytest.approx(np.exp(-DT))
    assert v == pytest.approx((1-np.exp(-2*DT))/2)
    s = study()
    assert abs(s["moment_mean"]-s["analytic_mean"]) < 0.004
    assert abs(s["moment_variance"]-s["analytic_variance"]) < 0.002
    errors = list(s["coupled_euler_rmse"].values())
    assert all(a > b for a,b in pairwise(errors))
    assert 1.8 < errors[-2]/errors[-1] < 2.2


def test_conditional_mean_independent_gaussian_covariance():
    x = np.random.default_rng(4).normal(size=(3,32))
    s = 0.07
    j = np.arange(32)
    cov = 0.5*np.exp(-DT*np.abs(j[:,None]-j))+s*s*np.eye(32)
    cross = 0.5*np.exp(-DT*(31+np.asarray(HORIZONS)[None,:]-j[:,None]))
    truth = x @ np.linalg.solve(cov, cross)
    np.testing.assert_allclose(conditional_mean(x,s), truth, atol=1e-12)


def test_group_split_and_causal_history():
    a = generate(96)
    assert a["state"].shape == (20,96)
    assert a["noise_scale"] == pytest.approx(0.1*a["state"][:12].std())
    assert not set(a["train"]) & set(a["locked"])
    assert not set(a["dev"]) & set(a["locked"])
    x,y,origin = windows(a["obs"], a["locked"])
    g,t=origin[0]
    np.testing.assert_array_equal(x[0],a["obs"][g,t-31:t+1])
    np.testing.assert_array_equal(y[0],a["obs"][g,t+np.asarray(HORIZONS)])


def test_bad_transition():
    with pytest.raises(ValueError):
        transition(-1)
