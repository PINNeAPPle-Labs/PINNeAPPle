"""Validate row identities in external Saltelli runs before estimating indices."""
import numpy as np
import pytest

from pinneapple_analysis.sensitivity import saltelli_design, sobol_from_runs


@pytest.fixture
def runs():
    space = {"x": (0, 1), "y": (0, 1)}
    X, _ = saltelli_design(space, 64, seed=7)
    ids = np.arange(len(X))
    Y = X[:, 0] + 0.01 * X[:, 1]
    return space, ids, Y


def estimate(space, ids, Y):
    return sobol_from_runs(space, 64, ids, Y, seed=7, n_boot=0)


@pytest.mark.parametrize("kind", ["fractional", "negative_fractional", "nan", "infinity", "complex", "bool", "text"])
def test_invalid_run_ids_are_rejected(runs, kind):
    space, ids, Y = runs
    bad = list(ids)
    bad[0] = {
        "fractional": 0.25,
        "negative_fractional": -0.25,
        "nan": np.nan,
        "infinity": np.inf,
        "complex": 0j,
        "bool": False,
        "text": "not-a-row",
    }[kind]
    with pytest.raises(ValueError, match="run ids"):
        estimate(space, bad, Y)


@pytest.mark.parametrize("prepend", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_duplicate_runs_are_rejected_regardless_of_order(runs, prepend, conflict):
    space, ids, Y = runs
    value = 100.0 if conflict else Y[0]
    bad_ids = np.r_[0, ids] if prepend else np.r_[ids, 0]
    bad_outputs = np.r_[value, Y] if prepend else np.r_[Y, value]
    with pytest.raises(ValueError, match="duplicate"):
        estimate(space, bad_ids, bad_outputs)


def test_shuffled_valid_integral_ids_keep_estimates(runs):
    space, ids, Y = runs
    base = estimate(space, ids, Y)
    order = np.random.default_rng(8).permutation(len(ids))
    for valid in (ids[order], ids[order].astype(float), ids[order].astype(str)):
        actual = estimate(space, valid, Y[order])
        np.testing.assert_allclose(actual.S1, base.S1)
        np.testing.assert_allclose(actual.ST, base.ST)


@pytest.mark.parametrize("kind", ["missing", "failed", "out_of_range", "huge"])
def test_existing_run_errors_are_preserved(runs, kind):
    space, ids, Y = runs
    if kind == "missing":
        with pytest.raises(ValueError, match="missing"):
            estimate(space, ids[1:], Y[1:])
    elif kind == "failed":
        Y[0] = np.nan
        with pytest.raises(ValueError, match="missing or not finite"):
            estimate(space, ids, Y)
    else:
        bad = list(ids)
        bad[0] = len(ids) if kind == "out_of_range" else 2**80
        with pytest.raises(ValueError, match="run ids must be in"):
            estimate(space, bad, Y)
