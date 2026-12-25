"""Independent checks of trajectory math and chronology."""
import numpy as np
import pytest

from pinneapple_systems.time_series import synthetic
from pinneapple_systems.time_series.forecast_lab.double_well_reference import (
    HORIZONS,
    conformal_radius,
    exact_deterministic,
    generate,
    integrate,
    shared_paths,
    windows,
)


def test_existing_noiseless_contract():
    n, sub, seed = 61, 100, 7
    dw = np.random.default_rng(seed).standard_normal((n, sub)) * np.sqrt(0.1 / sub)
    old = synthetic.double_well(n=n, sub=sub, seed=seed, noise=0)
    np.testing.assert_allclose(integrate(dw), old.state[:, 0], atol=1e-14)


def test_independent_deterministic_limit():
    truth = exact_deterministic(np.arange(100) * 0.1)
    errors = [np.linalg.norm(integrate(np.zeros((100, n)), sigma=0, x0=0.5) - truth) for n in (25, 50, 100)]
    assert errors[0] > errors[1] > errors[2]
    assert 1.9 < errors[0] / errors[1] < 2.1
    np.testing.assert_allclose(integrate(np.zeros((100, 2)), sigma=0), 1)


def test_shared_path_convergence():
    paths = shared_paths(10800)
    coarse = np.linalg.norm(paths[25] - paths[400])
    fine = np.linalg.norm(paths[200] - paths[400])
    assert fine < coarse


def test_group_split_and_causality():
    data = generate(n=192)
    assert data["state"].shape == (20, 192)
    assert len(set(data["train"]) | set(data["dev"]) | set(data["locked"])) == 20
    assert not set(data["train"]) & set(data["locked"])
    assert data["noise_scale"] == pytest.approx(0.1 * data["state"][data["train"]].std())
    x, y, origins = windows(data["obs"], data["locked"])
    group, origin = origins[0]
    np.testing.assert_array_equal(x[0], data["obs"][group, origin - 31:origin + 1])
    np.testing.assert_array_equal(y[0], data["obs"][group, origin + np.asarray(HORIZONS)])
    assert set(origins[:, 0]) == set(data["locked"])


def test_validation_radius():
    truth = np.arange(20)[:, None]
    assert conformal_radius(np.zeros_like(truth), truth)[0] == 18


@pytest.mark.parametrize("bad", [np.zeros((0, 1)), np.array([[np.nan]]), np.array([0.0])])
def test_invalid_increments(bad):
    with pytest.raises(ValueError):
        integrate(bad)
