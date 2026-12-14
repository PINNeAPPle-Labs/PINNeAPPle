"""A filter checked against the exact posterior, not against itself."""
from __future__ import annotations

import numpy as np
import pytest

from pinneapple_analysis.state_estimation import (
    ExtendedKalmanFilter,
    LinearGaussian,
    Reference,
    compare,
    filter_trajectory,
    require_agreement,
    trajectory,
)
from pinneapple_analysis.state_estimation.reference import ReferenceDisagreement

F = np.array([[1.0, 0.1], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])
Q = np.diag([1e-4, 1e-4])
R = np.array([[1e-2]])


def _observations(n: int = 12, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.array([0.0, 1.0])
    out = []
    for _ in range(n):
        x = F @ x + rng.normal(0.0, 0.01, 2)
        out.append(H @ x + rng.normal(0.0, 0.1, 1))
    return np.array(out)


def _model(**kwargs) -> LinearGaussian:
    return LinearGaussian(F=F, H=H, Q=Q, R=R, **kwargs)


def _ekf_trajectory(model: LinearGaussian, ys: np.ndarray, *, q_scale: float = 1.0,
                    p0_scale: float = 1.0) -> Reference:
    """The library's EKF, wired by hand so a deliberately wrong setting can be injected."""
    filt = ExtendedKalmanFilter(
        n_state=2, n_obs=1,
        f=lambda x: model.F @ x,
        h=lambda x: model.H @ x,
        Q=model.Q * q_scale,
        R=model.R,
        F_jac=lambda _x: model.F,
        H_jac=lambda _x: model.H,
    )
    filt.initialize(np.zeros(2), np.eye(2) * p0_scale)
    means, covs = [filt.x.copy()], [filt.P.copy()]
    for y in ys:
        filt.step(y)
        means.append(filt.x.copy())
        covs.append(filt.P.copy())
    return Reference(mean=np.array(means), cov=np.array(covs),
                     precision=np.zeros((0, 0)), n_observed=len(ys), n_missing=0)


def test_the_filter_reproduces_the_exact_posterior_on_a_linear_model():
    ys = _observations()
    exact = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    result = compare(filter_trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2)), exact)
    assert result.passed, result.describe()
    assert result.max_state_error < 1e-10
    assert result.max_cov_error < 1e-10
    # agreement this tight is only possible if both sides solved the same problem:
    # the states are not near zero, so it is not a comparison of two trivial answers
    assert np.abs(exact.mean).max() > 0.1


def test_the_comparison_has_teeth_a_wrong_process_noise_is_caught():
    ys = _observations()
    exact = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    wrong = compare(_ekf_trajectory(_model(), ys, q_scale=100.0), exact)
    assert not wrong.passed
    assert wrong.max_cov_error > 1e-3
    with pytest.raises(ReferenceDisagreement):
        require_agreement(wrong)


def test_a_wrong_prior_is_caught_as_well():
    ys = _observations()
    exact = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    wrong = compare(_ekf_trajectory(_model(), ys, p0_scale=4.0), exact)
    assert not wrong.passed


def test_a_gap_is_a_prediction_on_both_sides_and_still_agrees():
    ys = _observations()
    ys[3] = np.nan
    ys[4] = np.nan
    model = _model()
    exact = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2))
    result = compare(filter_trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2)), exact)
    assert exact.n_missing == 2
    assert result.passed, result.describe()


def test_a_partially_observed_step_uses_only_the_measured_rows():
    model = LinearGaussian(F=F, H=np.array([[1.0, 0.0], [0.0, 1.0]]), Q=Q, R=np.diag([1e-2, 4e-2]))
    rng = np.random.default_rng(3)
    ys = rng.normal(0.0, 1.0, (8, 2))
    ys[2, 1] = np.nan
    ys[5, 0] = np.nan
    exact = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2))
    result = compare(filter_trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2)), exact)
    assert result.passed, result.describe()


def test_a_control_input_is_part_of_the_model_on_both_sides():
    n = 10
    model = _model(B=np.array([[0.0], [1.0]]), control=np.full((n, 1), 0.05))
    ys = _observations(n)
    exact = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2))
    result = compare(filter_trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2)), exact)
    assert result.passed, result.describe()
    # the input moves the state away from where the input-free model would put it
    free = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    assert np.abs(exact.mean[:, 1] - free.mean[:, 1]).max() > 1e-3


def test_the_filtered_and_smoothed_marginals_are_different_answers():
    """The trap this module exists to avoid: they are not interchangeable."""
    ys = _observations()
    model = _model()
    filtered = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2))
    smoothed = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2), mode="smoother")
    assert np.abs(filtered.mean[1:-1] - smoothed.mean[1:-1]).max() > 1e-2
    # the last block has every observation on both sides, so the two must meet there
    assert np.allclose(filtered.mean[-1], smoothed.mean[-1], atol=1e-10)
    assert np.allclose(filtered.cov[-1], smoothed.cov[-1], atol=1e-10)


def test_the_filter_is_compared_against_a_filter_and_never_against_the_smoother():
    ys = _observations()
    model = _model()
    filtered = filter_trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2))
    smoothed = trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2), mode="smoother")
    assert not compare(filtered, smoothed).passed


def test_the_exact_posterior_is_a_well_posed_problem():
    ys = _observations()
    exact = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    assert exact.is_positive_definite()
    assert exact.conditioning() < 1e6
    assert exact.n_steps == len(ys)
    assert exact.mean.shape == (len(ys) + 1, 2)
    assert np.allclose(exact.mean[0], [0.0, 0.0])  # index 0 is the prior, unchanged


def test_the_model_rejects_shapes_that_would_produce_a_nonsense_posterior():
    with pytest.raises(ValueError, match="F must be square"):
        LinearGaussian(F=np.zeros((2, 3)), H=H, Q=Q, R=R)
    with pytest.raises(ValueError, match="H must be"):
        LinearGaussian(F=F, H=np.zeros((1, 3)), Q=Q, R=R)
    with pytest.raises(ValueError, match="Q must be"):
        LinearGaussian(F=F, H=H, Q=np.eye(3), R=R)
    with pytest.raises(ValueError, match="B must have"):
        LinearGaussian(F=F, H=H, Q=Q, R=R, B=np.zeros((3, 1)))


def test_mismatched_trajectories_are_refused_rather_than_broadcast():
    ys = _observations()
    exact = trajectory(_model(), ys, x0=[0.0, 0.0], P0=np.eye(2))
    with pytest.raises(ValueError, match="shapes differ"):
        compare(exact, trajectory(_model(), ys[:5], x0=[0.0, 0.0], P0=np.eye(2)))


def test_an_unknown_mode_is_named_not_silently_defaulted():
    with pytest.raises(ValueError, match="mode must be"):
        trajectory(_model(), _observations(), x0=[0.0, 0.0], mode="kalman")


def test_the_comparison_records_what_it_compared():
    ys = _observations()
    ys[1] = np.nan
    model = _model()
    result = compare(filter_trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2)),
                     trajectory(model, ys, x0=[0.0, 0.0], P0=np.eye(2)))
    payload = result.to_dict()
    assert payload["passed"] is True
    assert payload["n_steps"] == len(ys)
    assert payload["tolerance"] == pytest.approx(1e-8)
    assert any("no observation" in note for note in payload["notes"])
    assert "agrees" in result.describe()
