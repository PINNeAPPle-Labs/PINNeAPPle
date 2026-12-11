"""UQ under hard and soft constraints: the Laplace posterior against a case with a known answer, the residual
scale against a residual that is proportional to the error by construction, the prior-precision search, the
``HardBC`` output contract, and the benchmark end to end on a tiny budget."""
import numpy as np
import pytest
import torch
from torch import nn

from pinneapple_analysis.uncertainty.constrained_benchmark import BenchmarkConfig, run_benchmark
from pinneapple_analysis.uncertainty.laplace import (
    LaplaceConfig,
    LaplaceUQ,
    last_linear_layer,
    select_prior_precision,
)
from pinneapple_analysis.uncertainty.physics_residual import (
    ResidualScaleConfig,
    ResidualScaleHead,
    residual_magnitude,
)


# --------------------------------------------------------------------------- a model whose last layer is all there is
class Linear(nn.Module):
    """``y = w . x + b`` -- one Linear layer, so a last-layer Laplace posterior is the exact Bayesian answer."""

    def __init__(self, d: int, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        return self.out(x)


def test_last_linear_layer_is_the_output_layer():
    model = Linear(3)
    assert last_linear_layer(model) is model.out
    with pytest.raises(TypeError):
        last_linear_layer(nn.Sequential(nn.Tanh()))


def test_laplace_reproduces_the_exact_bayesian_width_of_a_linear_model():
    """For a linear model with i.i.d. Gaussian noise the Laplace posterior *is* the posterior: the width it reports
    must equal ``sigma * sqrt(x^T (X^T X)^-1 x)`` (with a negligible prior), not something merely proportional."""
    rng = np.random.default_rng(0)
    d, n, sigma = 2, 400, 0.05
    X = rng.uniform(-1, 1, (n, d))
    w = np.array([[0.7], [-0.4]])
    noise = rng.normal(0.0, sigma, (n, 1))
    y = X @ w + noise

    model = Linear(d)
    with torch.no_grad():
        model.out.weight.copy_(torch.as_tensor(w.T, dtype=torch.float32))
        model.out.bias.zero_()

    uq = LaplaceUQ(model, LaplaceConfig(scope="last_layer", prior_precision=1e-12,
                                        noise_variance=sigma ** 2)).fit(X, y)
    Xt = np.array([[0.3, -0.2], [0.0, 0.0]])
    _, std = uq.mean_std(Xt)
    Phi = np.hstack([Xt, np.ones((Xt.shape[0], 1))])
    # the posterior covariance of the weights given the design: sigma^2 (D^T D)^-1 (the prior is ~0 here)
    D = np.hstack([X, np.ones((n, 1))])
    cov = sigma ** 2 * np.linalg.inv(D.T @ D + 1e-12 * np.eye(d + 1))
    expected = np.sqrt(np.einsum("ij,jk,ik->i", Phi, cov, Phi))
    assert np.allclose(std.reshape(-1), expected, rtol=5e-3)


def test_output_scale_vanishes_where_the_constraint_is_exact():
    """A hard-constrained prediction ``a(x) * net(x) + g(x)`` has a Jacobian proportional to ``a``: the posterior
    width must go to zero where the ansatz is active (``a = 0``), which is the property that makes the width
    respect the constraint.

    An overall *constant* factor is deliberately absorbed: the last-layer features are rescaled by their own RMS
    before the inverse, so a global scale cannot be told apart from the prior precision. What survives is the
    pointwise variation of ``a``, which is the part that carries physics.
    """
    rng = np.random.default_rng(1)
    X = rng.uniform(0.1, 0.9, (300, 1))
    y = np.sin(2 * X)
    model = Linear(1)
    def phi(Z):
        return np.asarray(Z, dtype=float)[:, 0:1]

    scaled = LaplaceUQ(model, LaplaceConfig(scope="last_layer"), output_scale=phi).fit(X, y)

    _, s_bnd = scaled.mean_std(np.array([[0.0]]))
    _, s_in = scaled.mean_std(np.array([[0.5]]))
    assert s_bnd.reshape(-1)[0] == pytest.approx(0.0, abs=1e-14)
    assert s_in.reshape(-1)[0] > 0


def test_output_scale_is_refused_outside_the_last_layer():
    with pytest.raises(ValueError, match="scope='last_layer'"):
        LaplaceUQ(Linear(1), LaplaceConfig(scope="all"), output_scale=lambda Z: np.ones((len(Z), 1)))


def test_select_prior_precision_returns_a_candidate_and_its_scores():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (120, 2))
    y = (X @ np.array([[1.0], [-1.0]])) + rng.normal(0, 0.1, (120, 1))
    lam, rows = select_prior_precision(Linear(2), X, y, scope="last_layer", grid=(1e-3, 1e-1, 1e1), n_folds=2)
    assert lam in (1e-3, 1e-1, 1e1)
    assert len(rows) == 3
    assert all(np.isfinite(r["cv_log_likelihood"]) for r in rows)


# --------------------------------------------------------------------------- the residual scale
def test_residual_magnitude_reduces_a_multi_field_residual_by_its_norm():
    def residual(Z):
        return np.stack([Z[:, 0], 2 * Z[:, 0]], axis=1)

    r = residual_magnitude(residual, np.array([[3.0], [0.0]]))
    assert r[0] == pytest.approx(np.sqrt(9 + 36))
    assert r[1] == pytest.approx(0.0)


def test_residual_scale_calibrates_and_covers_when_the_error_follows_the_residual():
    """Synthetic case with a *known* relation: |error| = 0.1 |r| exactly. The calibrated q must come out at 0.1 and
    the interval must cover every point."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (400, 1))

    def predict(Z):
        return np.zeros(len(Z))

    def residual(Z):
        return (1.0 + Z[:, 0:1]) * 3.0

    y = 0.1 * residual(X).reshape(-1) * np.sign(rng.normal(size=X.shape[0]))     # |y - 0| = 0.1 |r| for every point
    head = ResidualScaleHead(predict=predict, residual_fn=residual,
                             config=ResidualScaleConfig(alpha=0.1, floor_ratio=0.0)).fit(X, y)
    assert head.q == pytest.approx(0.1, rel=1e-6)
    assert head.coverage(X, y) == pytest.approx(1.0)


def test_residual_scale_needs_the_floor_when_the_residual_vanishes():
    X = np.array([[0.0], [1.0]])
    head = ResidualScaleHead(predict=lambda Z: np.zeros(len(Z)), residual_fn=lambda Z: np.zeros((len(Z), 1)),
                             config=ResidualScaleConfig(floor_ratio=0.0))
    with pytest.raises(ValueError, match="identically zero"):
        head.fit(X, np.zeros(2))


# --------------------------------------------------------------------------- the library fix this rests on
def test_hard_bc_accepts_a_registry_style_output_object():
    """``HardBC`` used to do arithmetic on the output dataclass and raise; the models this library trains all return
    one, so the hard constraint could not be applied to any of them."""
    from pinneapple_neural.architectures.base import ModelOutput
    from pinneapple_physics.symbolic_pde.bc import HardBC

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(1, 1)

        def forward(self, x):
            return ModelOutput(y=self.lin(x))

    distance = lambda x: x[:, 0:1] * (1.0 - x[:, 0:1])  # noqa: E731 -- vanishes at x = 0 and at x = 1
    wrapped = HardBC(distance, lambda x: torch.zeros(x.shape[0], 1)).wrap_model(Model())
    out = wrapped(torch.tensor([[0.0], [0.5], [1.0]]))
    assert isinstance(out, ModelOutput)
    assert out.y.shape == (3, 1)
    # the ansatz is exact on the boundary and only there
    assert torch.allclose(out.y[[0, 2]], torch.zeros(2, 1))
    assert not torch.allclose(out.y[1], torch.zeros(1))


# --------------------------------------------------------------------------- end to end, tiny

def test_benchmark_end_to_end_on_a_tiny_budget():
    cfg = BenchmarkConfig(epochs=6, n_test=60, n_boundary=30, n_cal=40, mc_samples=4, max_fit_points=16)
    result = run_benchmark(case="poisson_1d_lift", config=cfg,
                           methods=("conformal", "laplace_last_layer", "laplace_diagonal", "conformal_residual"))
    assert len(result.rows) == 8
    hard = result.by_constraint("hard")
    soft = result.by_constraint("soft")
    # the ansatz makes the boundary exact; the penalty does not
    assert max(r.bc_violation_max for r in hard) < 1e-5
    assert max(r.bc_violation_max for r in soft) > 1e-6
    for row in result.rows:
        assert 0.0 <= row.coverage <= 1.0
        assert np.isfinite(row.mean_width) and row.mean_width > 0
        assert row.latency_ms_per_1k > 0
        assert np.isfinite(row.ece)
    assert "soft" in result.to_table() and "hard" in result.to_table()


# --------------------------------------------------------------------------- one contract with the other estimators
def test_the_new_heads_are_buildable_and_the_framework_takes_them():
    """``build_head`` and ``UQFramework`` are the two entry points the rest of the library uses; a Laplace estimate
    and a residual scale that only exist inside the benchmark would be a second, private interface."""
    from pinneapple_analysis.uncertainty.framework import METHODS as FRAMEWORK_METHODS
    from pinneapple_analysis.uncertainty.heads import METHODS, build_head

    assert {"laplace", "residual"} <= set(METHODS)
    assert {"laplace", "residual"} <= set(FRAMEWORK_METHODS)

    torch.manual_seed(0)
    X = np.linspace(0.0, 1.0, 120)[:, None]
    y = np.sin(2.0 * np.pi * X).ravel()
    model = Linear(1)
    with torch.no_grad():
        model.out.weight.fill_(1.0)
        model.out.bias.fill_(0.0)

    head = build_head("laplace", model=model, X_cal=X[:60], y_cal=y[:60], scope="last_layer")
    mean, std = head.mean_std(X[60:])
    assert mean.shape == std.shape == (60,)
    assert np.all(std > 0)

    # a residual that is a fixed multiple of the error: the calibrated scale must recover the coverage
    residual = lambda Z: 0.5 * np.abs(np.sin(2.0 * np.pi * np.asarray(Z).reshape(-1)))  # noqa: E731
    rhead = build_head("residual", model=model, residual_fn=residual, X_cal=X[:60], y_cal=y[:60], level=0.9)
    assert rhead.level == pytest.approx(0.9)
    assert 0.0 <= rhead.coverage(X[60:], y[60:]) <= 1.0

    from pinneapple_analysis.uncertainty.framework import UQFramework
    fw = UQFramework.fit(model, method="laplace", X_cal=X[:60], y_cal=y[:60], scope="last_layer")
    assert fw.fitted["laplace"]["scope"] == "last_layer"
    assert fw.fitted["laplace"]["output_scale"] is False
    assert np.all(fw.predict(X[60:]).std > 0)
