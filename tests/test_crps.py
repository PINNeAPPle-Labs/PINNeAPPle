"""CRPS against independent references: direct numerical integration of
(F(x) - 1{x >= y})^2, the O(M^2) pairwise definition, and the deterministic limit."""
import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from pinneapple_analysis.uncertainty.posterior_metrics import (
    crps_ensemble,
    crps_gaussian,
    energy_score,
)


@pytest.mark.parametrize("mu,sigma,y", [(0.0, 1.0, 0.3), (2.0, 0.5, -1.0), (-1.0, 3.0, -1.0)])
def test_gaussian_closed_form_matches_integral_definition(mu, sigma, y):
    f = lambda x: (norm.cdf(x, mu, sigma) - (x >= y)) ** 2  # noqa: E731
    ref = integrate.quad(f, -np.inf, y, limit=200)[0] + integrate.quad(f, y, np.inf, limit=200)[0]
    assert crps_gaussian(mu, sigma, y) == pytest.approx(ref, rel=1e-8)


def test_deterministic_limit():
    assert crps_gaussian(1.0, 0.0, 3.5) == pytest.approx(2.5)
    assert crps_ensemble(np.full((5, 1), 1.0), np.array([3.5]))[0] == pytest.approx(2.5)


def test_ensemble_sorted_identity_equals_pairwise_definition():
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((17, 4, 3)), rng.standard_normal((4, 3))
    pair = np.abs(x[:, None] - x[None]).sum(axis=(0, 1))
    ref = np.abs(x - y).mean(0) - 0.5 * pair / 17 ** 2
    ref_fair = np.abs(x - y).mean(0) - 0.5 * pair / (17 * 16)
    np.testing.assert_allclose(crps_ensemble(x, y), ref, rtol=1e-12)
    np.testing.assert_allclose(crps_ensemble(x, y, fair=True), ref_fair, rtol=1e-12)


def test_large_gaussian_ensemble_converges_to_closed_form():
    rng = np.random.default_rng(1)
    mu, sigma, y = 0.7, 1.3, -0.2
    x = mu + sigma * rng.standard_normal((200_000, 1))
    assert crps_ensemble(x, np.array([y]), fair=True)[0] == pytest.approx(crps_gaussian(mu, sigma, y), rel=1e-2)


@pytest.mark.parametrize("p", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("n_draws", [1, 7, 257])
def test_energy_score_matches_direct_joint_definition(p, n_draws):
    rng = np.random.default_rng(3610)
    draws = rng.normal(size=(n_draws, 3, 2))
    y = rng.normal(size=(3, 2))
    scale = np.array([2.0, 0.3])
    x, truth = draws / scale, y / scale
    # Independent, literal all-pairs definition, including the diagonal.
    skill = np.linalg.norm(x - truth, axis=-1) ** p
    pair = np.linalg.norm(x[:, None] - x[None, :], axis=-1) ** p
    ref = skill.mean(axis=0) - 0.5 * pair.mean(axis=(0, 1))
    result = energy_score(draws, y, p=p, field_scale=scale)
    np.testing.assert_allclose(result["per_case"], ref, rtol=1e-12, atol=1e-12)
    assert result["mean"] == pytest.approx(ref.mean(), abs=1e-12)


def test_scalar_energy_score_reduces_to_empirical_crps():
    rng = np.random.default_rng(6)
    draws, y = rng.normal(size=(17, 4)), rng.normal(size=4)
    result = energy_score(draws, y)
    np.testing.assert_allclose(result["per_case"], crps_ensemble(draws, y), atol=1e-12)
    np.testing.assert_allclose(
        energy_score(draws[..., None], y[..., None])["per_case"],
        result["per_case"],
    )
    np.testing.assert_allclose(
        energy_score(draws, y, field_scale=np.array([2.0]))["per_case"],
        result["per_case"] / 2.0,
    )


def test_energy_score_isotropic_gaussian_matches_rayleigh_mean():
    rng = np.random.default_rng(3610)
    sigma = 1.3
    draws = sigma * rng.normal(size=(2048, 1, 2))
    # At y=mu=0 the norms of X and X-X' are Rayleigh with scales
    # sigma and sqrt(2)*sigma. E[Rayleigh(s)] = s*sqrt(pi/2).
    expected = sigma * (np.sqrt(np.pi / 2) - np.sqrt(np.pi) / 2)
    assert energy_score(draws, np.zeros((1, 2)))["mean"] == pytest.approx(
        expected, abs=0.025,
    )


def test_energy_score_penalizes_overconfident_wrong_forecast():
    y = np.array([[-1.0, -1.0], [1.0, 1.0]])
    honest = np.array([[[-1.0, -1.0]] * 2, [[1.0, 1.0]] * 2])
    sharp = np.zeros_like(honest)
    wide_score = energy_score(honest, y)["mean"]
    sharp_score = energy_score(sharp, y)["mean"]
    assert wide_score == pytest.approx(np.sqrt(2) / 2)
    assert sharp_score == pytest.approx(np.sqrt(2))
    assert wide_score < sharp_score


def test_joint_energy_score_distinguishes_equal_marginals():
    y = np.array([[1.0, 1.0]])
    correlated = np.array([[[-1.0, -1.0]], [[1.0, 1.0]]])
    anticorrelated = np.array([[[-1.0, 1.0]], [[1.0, -1.0]]])
    np.testing.assert_allclose(
        crps_ensemble(correlated, y), crps_ensemble(anticorrelated, y),
    )
    assert energy_score(correlated, y)["mean"] < energy_score(anticorrelated, y)["mean"]


def test_energy_score_deterministic_and_permutation_limits():
    y = np.array([[0.0, 0.0], [1.0, 1.0]])
    draws = np.array([[[3.0, 4.0], [1.0, 1.0]]])
    np.testing.assert_allclose(energy_score(draws, y)["per_case"], [5.0, 0.0])
    np.testing.assert_allclose(
        energy_score(np.repeat(draws, 3, axis=0), y)["per_case"], [5.0, 0.0],
    )
    draws = np.concatenate([draws, draws + 1, draws - 2])
    np.testing.assert_allclose(
        energy_score(draws, y)["per_case"],
        energy_score(draws[::-1], y)["per_case"],
    )
    assert energy_score(y[None, :, :], y)["mean"] == 0.0


@pytest.mark.parametrize("draws,y", [
    (np.ones(3), np.ones(3)),
    (np.ones((2, 3, 4, 5)), np.ones((3, 4, 5))),
    (np.empty((0, 3)), np.ones(3)),
    (np.empty((1, 0)), np.empty(0)),
    (np.empty((1, 2, 0)), np.empty((2, 0))),
    (np.ones((2, 3)), np.ones((3, 1))),
    (np.ones((2, 3, 2)), np.ones((3, 1))),
    (np.array([[np.nan]]), np.zeros(1)),
    (np.ones((2, 1)), np.array([np.inf])),
    (np.array([[1 + 2j]]), np.zeros(1)),
])
def test_energy_score_rejects_invalid_shapes_and_values(draws, y):
    with pytest.raises(ValueError):
        energy_score(draws, y)


@pytest.mark.parametrize("p", [0.0, -1.0, 2.0, 3.0, np.inf, np.nan])
def test_energy_score_rejects_invalid_exponent(p):
    with pytest.raises(ValueError, match="p must"):
        energy_score(np.ones((2, 1)), np.zeros(1), p=p)


@pytest.mark.parametrize("scale", [[1.0], [0.0, 1.0], [1.0, -1.0], [np.nan, 1.0], [1.0, np.inf]])
def test_energy_score_rejects_invalid_field_scale(scale):
    with pytest.raises(ValueError, match="field_scale"):
        energy_score(np.ones((2, 1, 2)), np.zeros((1, 2)), field_scale=scale)
