"""Uncertainty heads and recalibration: each head against a case whose answer is known, a deliberately
miscalibrated model that the coverage check must flag, and the recalibrators bringing it back into the band."""
import numpy as np
import pytest

from pinneapple_analysis.uncertainty.heads import (
    ConformalHead,
    EnsembleHead,
    GPHead,
    MCDropoutHead,
    build_head,
    mean_std,
)
from pinneapple_analysis.uncertainty.recalibration import (
    TemperatureScaling,
    VarianceScaling,
    recalibrate,
    weighted_quantile,
)
from pinneapple_lab.uq import coverage

LEVEL = 0.9
TOL = 0.07                       # the same band pinneapple_lab.uq.coverage_check uses


def _truth_noise(n: int, noise: float = 0.1, seed: int = 0):
    """``x``, the noise-free truth and the noisy targets: the noise level is known, so any width can be checked."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    f = np.sin(6 * x)
    return x, f, f + rng.normal(0.0, noise, n)


def _in_band(c: float, level: float = LEVEL, tol: float = TOL) -> bool:
    return level - tol <= c <= level + tol


# --------------------------------------------------------------------------------------------- ensemble
def test_ensemble_head_answers_known_members_exactly():
    """Members built as ``f + c_k g`` have a mean and a standard deviation that can be written down."""
    x = np.linspace(0, 1, 7)
    f, g = np.sin(3 * x), x ** 2
    c = np.array([-0.3, -0.1, 0.0, 0.1, 0.3])
    head = EnsembleHead([lambda _x, k=k: f + c[k] * g for k in range(len(c))], level=0.9)
    mean, std = head.mean_std(x)
    np.testing.assert_allclose(mean, f)                                  # the c_k sum to zero
    np.testing.assert_allclose(std, np.sqrt(np.sum((c - c.mean()) ** 2) / (len(c) - 1)) * g)
    _, lower, upper = head.intervals(x)
    assert np.all(lower <= mean) and np.all(upper >= mean)
    assert np.any(upper > mean)                                          # the width is not zero everywhere


def test_ensemble_head_refuses_one_member():
    with pytest.raises(ValueError, match="at least two members"):
        EnsembleHead([lambda X: X])


def test_ensemble_of_torch_modules_matches_the_numpy_call():
    import torch
    x = np.linspace(-1, 1, 5)[:, None]
    mods = []
    for w in (2.0, 3.0):                                                 # members predict 2x and 3x
        m = torch.nn.Linear(1, 1)
        with torch.no_grad():
            m.weight.fill_(w)
            m.bias.zero_()
        mods.append(m)
    mean, std = EnsembleHead(mods).mean_std(x)
    np.testing.assert_allclose(mean[:, 0], 2.5 * x[:, 0], rtol=1e-6)
    np.testing.assert_allclose(std[:, 0], np.abs(x[:, 0]) / np.sqrt(2), rtol=1e-6)   # ddof = 1 over two members


# --------------------------------------------------------------------------------------------- conformal
def test_conformal_head_has_the_finite_sample_coverage():
    """A finite-sample quantile of the calibration residuals: the measured coverage on fresh data is the nominal
    level, and a constant-width interval under a homoscedastic noise does not need any Gaussian assumption."""
    x, f, y = _truth_noise(4000, noise=0.1, seed=1)
    xc, yc = x[:2000], y[:2000]
    xt, yt = x[2000:], y[2000:]
    head = ConformalHead(lambda X: np.sin(6 * np.asarray(X).ravel()), level=LEVEL).calibrate(xc, yc)
    assert head.quantile_ == pytest.approx(1.645 * 0.1, rel=0.06)       # the 90 % half-width of N(0, 0.1)
    assert head.guarantee and head.n_cal == 2000
    c = head.coverage(xt, yt)
    assert _in_band(c), c
    mean, std = head.mean_std(xt)
    np.testing.assert_allclose(std, np.full_like(std, head.quantile_ / 1.6448536269514722), rtol=1e-9)
    np.testing.assert_allclose(mean.ravel(), np.sin(6 * xt), rtol=1e-12)   # the head does not move the model


def test_conformal_head_needs_calibration_first():
    with pytest.raises(RuntimeError, match="calibrate"):
        ConformalHead(lambda X: np.asarray(X)).mean_std(np.zeros((3, 1)))


# --------------------------------------------------------------------------------------------- GP
def test_gp_head_reports_the_posterior_width_that_covers_the_noise():
    """A GP with a fitted noise term on data whose noise level is known: its 90 % interval covers 90 % of fresh
    draws (the GP estimates the noise, the test only measures the consequence)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    x = np.linspace(0, 1, 60)
    xtest = np.linspace(0.02, 0.98, 200)
    rng = np.random.default_rng(3)
    y = np.sin(6 * x) + rng.normal(0, 0.1, x.size)
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(0.2) + WhiteKernel(1e-2), normalize_y=True,
                                  random_state=0).fit(x[:, None], y)
    head = GPHead(gp, level=LEVEL)
    mu, sd = head.mean_std(xtest[:, None])
    assert np.all(sd > 0) and np.allclose(mu, np.sin(6 * xtest), atol=0.1)
    ytest = np.sin(6 * xtest) + rng.normal(0, 0.1, xtest.size)
    assert _in_band(head.coverage(xtest[:, None], ytest), tol=0.09)


def test_gp_head_refuses_a_process_without_a_width():
    from pinneapple_neural.architectures.rom import ParametricPOD
    P = np.random.default_rng(0).uniform(size=(30, 2))
    rom = ParametricPOD(r=3, energy=None, regressor="rbf").fit(P, np.sin(P[:, 0])[:, None])
    with pytest.raises(ValueError, match="no predictive standard deviation"):
        GPHead(rom).mean_std(P[:4])


# --------------------------------------------------------------------------------------------- MC dropout
def test_mc_dropout_head_matches_the_dropout_variance():
    """Dropout on the hidden activations has a closed-form variance: for ``mask / (1 - p)`` on independent Bernoulli
    masks, ``var = sum_j (w_j h_j)^2 p / (1 - p)``. The MC estimate must land on it."""
    import torch
    p = 0.25
    net = torch.nn.Sequential(torch.nn.Linear(1, 4, bias=False), torch.nn.Linear(4, 1, bias=False)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0], [-2.0], [0.5], [3.0]], dtype=torch.float64))
        net[1].weight.copy_(torch.tensor([[0.7, -1.1, 0.4, 0.9]], dtype=torch.float64))
    x = np.array([[0.3], [0.8]])
    head = MCDropoutHead(net, n_samples=4000, dropout_p=p, seed=7, level=LEVEL)
    mean, std = head.mean_std(x)
    h = x[:, 0:1] * np.array([1.0, -2.0, 0.5, 3.0])                     # hidden activations (no bias, no nonlinearity)
    w = np.array([0.7, -1.1, 0.4, 0.9])
    expected_std = np.sqrt(np.sum((h * w) ** 2, axis=1) * p / (1 - p))
    np.testing.assert_allclose(std[:, 0], expected_std, rtol=0.08)      # MC error of a std over 4000 samples
    np.testing.assert_allclose(mean[:, 0], h @ w, rtol=0.02)            # the mask is unbiased


def test_mc_dropout_head_refuses_a_single_sample():
    with pytest.raises(ValueError, match="n_samples"):
        MCDropoutHead(object(), n_samples=1)


# --------------------------------------------------------------------------------------------- recalibration
def test_variance_scaling_fixes_an_over_confident_model():
    """The interval is three times too narrow: the coverage check flags it, and scaling by the residual RMS brings
    the measured coverage of unseen data into the band."""
    x, f, y = _truth_noise(6000, noise=0.1, seed=5)
    mu = np.sin(6 * x)
    raw = np.full_like(mu, 0.1 / 3.0)
    cal, test = slice(0, 2000), slice(2000, 6000)
    c0 = coverage(y[test], mu[test], raw[test], LEVEL)
    assert c0 < LEVEL - TOL                                            # flagged: the interval is optimism
    sc = VarianceScaling().fit(mu[cal], y[cal], raw[cal])
    assert sc.factor == pytest.approx(3.0, rel=0.1) and sc.n_cal == 2000
    m1, s1 = sc.apply(mu[test], raw[test])
    c1 = coverage(y[test], m1, s1, LEVEL)
    assert _in_band(c1), (c0, c1)
    assert np.allclose(m1, mu[test])                                    # the mean is not moved


def test_temperature_scaling_fixes_an_under_confident_model():
    x, f, y = _truth_noise(6000, noise=0.1, seed=6)
    mu = np.sin(6 * x)
    raw = np.full_like(mu, 1.0)                                        # ten times too wide: 0.99 coverage at 90 %
    cal, test = slice(0, 2000), slice(2000, 6000)
    c0 = coverage(y[test], mu[test], raw[test], LEVEL)
    assert c0 > LEVEL + TOL
    ts = TemperatureScaling(level=LEVEL).fit(mu[cal], y[cal], raw[cal])
    assert ts.temperature == pytest.approx(0.1, rel=0.15)
    m1, s1 = ts.apply(mu[test], raw[test])
    c1 = coverage(y[test], m1, s1, LEVEL)
    assert _in_band(c1), (c0, c1)


def test_weighted_quantile_is_the_step_inverse_cdf():
    assert weighted_quantile([3.0, 1.0, 2.0], [1.0, 1.0, 1.0], 0.33) == 1.0
    assert weighted_quantile([3.0, 1.0, 2.0], [1.0, 1.0, 1.0], 0.5) == 2.0
    assert weighted_quantile([3.0, 1.0, 2.0], [1.0, 10.0, 1.0], 0.5) == 1.0     # the weight decides, not the order
    assert weighted_quantile([3.0, 1.0], [1.0, 1.0], 1.0) == 3.0
    with pytest.raises(ValueError, match="q must be"):
        weighted_quantile([1.0], [1.0], 0.0)
    with pytest.raises(ValueError, match="weights"):
        weighted_quantile([1.0], [-1.0], 0.5)


def test_calibrators_round_trip_and_reject_bad_input():
    x, f, y = _truth_noise(50, seed=2)
    mu, sd = np.sin(6 * x), np.full(50, 0.2)
    for cal in (VarianceScaling().fit(mu, y, sd), TemperatureScaling(level=0.9).fit(mu, y, sd)):
        back = type(cal).from_dict(cal.to_dict())
        assert back.to_dict() == cal.to_dict()
        m0, s0 = cal.apply(mu, sd)
        np.testing.assert_allclose(m0, mu)
        np.testing.assert_allclose(s0, sd * (cal.factor if isinstance(cal, VarianceScaling) else cal.temperature))
    assert isinstance(recalibrate("variance", mu, y, sd), VarianceScaling)
    assert isinstance(recalibrate("temperature", mu, y, sd), TemperatureScaling)
    with pytest.raises(ValueError, match="unknown calibrator"):
        recalibrate("fancy", mu, y, sd)
    with pytest.raises(ValueError, match="strictly positive"):
        VarianceScaling().fit(mu, y, np.zeros(50))
    with pytest.raises(ValueError, match="NaN"):
        VarianceScaling().fit(mu, np.full(50, np.nan), sd)
    with pytest.raises(RuntimeError, match="fit the calibrator"):
        VarianceScaling().scale(sd)


# --------------------------------------------------------------------------------------------- dispatch
def test_mean_std_dispatch_and_build_head():
    x, f, y = _truth_noise(200, seed=4)
    members = [lambda X, k=k: np.sin(6 * np.asarray(X)) + 0.05 * k for k in (-1.0, 0.0, 1.0)]
    mean, std = mean_std(None, x, method="ensemble", members=members, level=LEVEL)
    np.testing.assert_allclose(mean.ravel(), np.sin(6 * x))
    np.testing.assert_allclose(std.ravel(), np.full(std.size, 0.05))
    mean2, std2 = mean_std(lambda X: np.sin(6 * np.asarray(X).ravel()), x, method="conformal", X_cal=x, y_cal=y)
    assert np.allclose(mean2.ravel(), mean.ravel()) and np.all(std2 > 0)
    assert isinstance(build_head("gp", gp=_MeanStdStub()), GPHead)
    for bad in ("dropout", ""):
        with pytest.raises(ValueError, match="unknown uncertainty method"):
            build_head(bad)


class _MeanStdStub:
    def predict(self, X, return_std=True):
        return np.zeros(len(X)), np.ones(len(X))
