import numpy as np

from run import (
    AREA,
    EARLY,
    GROUPS,
    LOG_RATE,
    forward,
    jacobian,
    posterior,
    study,
    train_prior,
)


def test_independent_analytic_and_energy_limit():
    s = study()
    assert s["analytic_vs_dop853_max_C"] < 1e-7
    errors = np.asarray(s["energy_relative_error_trapezoid"])
    assert np.all(np.diff(errors) < 0)
    assert np.all(errors[:-1] / errors[1:] > 3.9)


def test_ratio_invariance_and_exact_rank_null():
    h, c, t0, air = 11.0, 450.0, 60.0, 23.0
    np.testing.assert_array_equal(
        forward(h * AREA / c, t0, air, EARLY),
        forward(2 * h * AREA / (2 * c), t0, air, EARLY),
    )
    j = jacobian(h, c, t0, air)
    np.testing.assert_allclose(j @ np.array([1.0, 1.0, 0.0, 0.0]), 0.0, atol=1e-14)
    s = np.linalg.svd(j, compute_uv=False)
    assert s[-1] / s[0] < 1e-12 and s[-2] / s[0] > 1e-4


def test_train_prior_isolated_and_capacity_prior_sensitivity():
    rng = np.random.default_rng(1)
    theta = rng.uniform(
        [7.0, 250.0, 45.0, 20.0], [15.0, 450.0, 75.0, 25.0], size=(20, 4)
    )
    a, b = train_prior(theta)
    theta[list(GROUPS["locked"])] = 1e5
    aa, bb = train_prior(theta)
    np.testing.assert_array_equal(a, aa)
    np.testing.assert_array_equal(b, bb)
    y = forward(0.0003, 60.0, 23.0, EARLY)
    p = posterior(y, a, b, 7)
    shifted = a.copy()
    shifted[3] += np.log(2)
    q = posterior(y, shifted, b, 7)
    assert len(p["weights"]) == len(LOG_RATE)
    np.testing.assert_allclose(p["weights"].sum(), 1.0)
    np.testing.assert_array_equal(p["rate"], q["rate"])
    np.testing.assert_array_equal(p["forecast"], q["forecast"])
    np.testing.assert_allclose(q["h"], 2 * p["h"])
