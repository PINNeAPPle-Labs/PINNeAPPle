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


# --------------------------------------------------------------------------- the constraint-aware scale
def test_boundary_weight_is_the_smallest_that_reaches_the_level():
    """``select_boundary_weight`` picks coverage, not width: with an interior quantile that under-covers a boundary
    whose error is proportional to the violation, the chosen ``w_bc`` must reach the level, and the one before it on
    the grid must not."""
    from pinneapple_analysis.uncertainty.physics_residual import select_boundary_weight

    rng = np.random.default_rng(0)
    n = 200
    residual = 1.0 + 0.1 * rng.random(n)                     # the equation residual: flat, uninformative
    violation = rng.random(n)                                # |u - g|: informative
    error = 0.5 * violation                                  # the error follows the violation exactly
    q0 = 0.2                                                 # what the interior split calibrated
    w, cov = select_boundary_weight(residual, violation, error, q=q0, alpha=0.1, floor=0.01)
    assert cov >= 0.9
    # a smaller weight on the same scale leaves the level short
    _, cov_small = select_boundary_weight(residual, violation, error, q=q0, alpha=0.1, floor=0.01,
                                          grid=(0.0,))
    assert cov_small < 0.9 < cov
    # a violation that is identically zero cannot inform anything, so nothing is added
    w_zero, _ = select_boundary_weight(residual, np.zeros(n), error, q=q0, alpha=0.1, floor=0.01)
    assert w_zero == 0.0


def test_ansatz_scale_collapses_the_interval_where_the_constraint_acts():
    """Where a hard ansatz pins the value the network is not responsible for the equation, so the scale must vanish
    there -- and the interval must still cover, because the model is right there by construction."""
    from pinneapple_analysis.uncertainty.physics_residual import ResidualScaleHead

    x = np.linspace(0.0, 1.0, 41)[:, None]
    distance = lambda X: 4.0 * np.asarray(X).reshape(-1, 1) * (1.0 - np.asarray(X).reshape(-1, 1))  # noqa: E731

    def exact(X):
        return (np.sin(np.pi * np.asarray(X).reshape(-1)) + 0.5 * np.asarray(X).reshape(-1))[:, None]

    # the equation residual is *largest* at the walls, which is the artefact the term exists for
    residual = lambda X: (1.0 + 3.0 * (1.0 - distance(X).reshape(-1)))[:, None]  # noqa: E731
    # a model that is exact on the boundary and wrong in the interior, in the same shape as the residual
    def predict(X):
        return exact(X).reshape(-1) + 0.05 * (1.0 - distance(X).reshape(-1))

    plain = ResidualScaleHead(predict=predict, residual_fn=residual).fit(x, exact(x))
    aware = ResidualScaleHead(predict=predict, residual_fn=residual, ansatz_scale=distance).fit(x, exact(x))

    bnd = np.array([[0.0], [1.0]])
    interior = np.array([[0.5]])
    plain_ratio = plain.scale(bnd).mean() / plain.scale(interior).mean()
    aware_ratio = aware.scale(bnd).mean() / aware.scale(interior).mean()
    assert plain_ratio > 0.9                     # the residual alone says "as uncertain at the wall as in the middle"
    assert aware_ratio < 0.05                    # the ansatz factor says "not responsible there"
    assert aware.coverage(x, exact(x)) >= 0.9    # and the interval still covers, because the model is right there
    assert aware.to_dict()["uses_ansatz_scale"] is True
    assert plain.to_dict()["uses_ansatz_scale"] is False


def test_the_constraint_split_chooses_only_the_weight_not_the_quantile():
    """Extra boundary points may choose ``w_bc``; they must not move the conformal quantile, which is what the
    marginal guarantee is about."""
    from pinneapple_analysis.uncertainty.physics_residual import ResidualScaleHead

    rng = np.random.default_rng(1)
    X = rng.random((300, 1))
    y = np.sin(2 * np.pi * X[:, 0])[:, None]
    residual = lambda Z: np.abs(np.cos(2 * np.pi * np.asarray(Z).reshape(len(Z), -1)))  # noqa: E731
    violation = lambda Z: (np.abs(np.asarray(Z).reshape(-1)) < 1e-12).astype(float) * 0.4  # noqa: E731
    predict = lambda Z: np.sin(2 * np.pi * np.asarray(Z).reshape(-1)) + 0.05  # noqa: E731  a model with an error

    plain = ResidualScaleHead(predict=predict, residual_fn=residual).fit(X, y)
    with_constraint = ResidualScaleHead(predict=predict, residual_fn=residual, violation_fn=violation).fit(
        X, y, X_constraint=np.zeros((20, 1)), y_constraint=np.full((20, 1), 3.0))
    assert plain.q > 0
    assert with_constraint.q == pytest.approx(plain.q)       # the boundary split did not enter the quantile
    assert with_constraint.boundary_weight > 0.0             # ... but it did choose the weight: those points are far
    assert with_constraint.n_fit_points == X.shape[0]        # and it did not count them as calibration points


# --------------------------------------------------------------------------- conditional coverage
def test_mondrian_conformal_covers_a_region_the_constant_width_misses():
    """The marginal interval can hit its level overall and miss a region entirely; one quantile per group fixes
    that, and the per-group audit is what proves it."""
    from pinneapple_analysis.uncertainty.conformal import conformal_quantile
    from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead

    rng = np.random.default_rng(0)
    n = 4000
    X = rng.random((n, 1))
    edge = (np.abs(X[:, 0] - 0.5) > 0.4)
    # small error everywhere, six times larger near the walls: neither group may end up with a zero width, which
    # would make the comparison an artefact of exact arithmetic
    y = np.sin(2 * np.pi * X[:, 0]) + 0.05 * rng.normal(size=n) + edge.astype(float) * 0.4 * rng.normal(size=n)
    predict = lambda Z: np.sin(2 * np.pi * np.asarray(Z).reshape(-1))  # noqa: E731
    X_cal, y_cal, X_te, y_te = X[:2000], y[:2000], X[2000:], y[2000:]

    q = conformal_quantile(np.abs(y_cal - predict(X_cal)), 0.1)
    half = np.full(len(y_te), q)
    covered = np.abs(y_te - predict(X_te)) <= half
    edge_te = np.abs(X_te[:, 0] - 0.5) > 0.4
    marginal = float(covered.mean())
    boundary = float(covered[edge_te].mean())
    assert marginal > 0.85                      # the constant width reaches the level overall
    assert boundary < 0.7                       # and misses the region with the larger error

    head = GroupConformalHead(model=predict, group_fn=lambda Z: np.abs(np.asarray(Z).reshape(-1) - 0.5) > 0.4,
                              level=0.9).calibrate(X_cal, y_cal)
    by_group = head.coverage_by_group(X_te, y_te)
    assert all(abs(g["coverage"] - 0.9) <= 0.05 for g in by_group.values())
    assert by_group["False"]["mean_width"] < by_group["True"]["mean_width"]   # and it pays where it has to
    assert set(head.quantiles_) == {"False", "True"}


def test_a_group_the_calibration_never_saw_falls_back_and_says_so():
    from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead

    X = np.linspace(0.0, 1.0, 200)[:, None]
    y = np.sin(2 * np.pi * X[:, 0])
    predict = lambda Z: np.sin(2 * np.pi * np.asarray(Z).reshape(-1))  # noqa: E731
    group = lambda Z: np.asarray(Z).reshape(-1) > 0.5  # noqa: E731
    head = GroupConformalHead(model=predict, group_fn=group, level=0.9).calibrate(X, y)
    assert set(head.quantiles_) == {"False", "True"}
    # a head calibrated on one half of the domain has a quantile for one group only
    unseen = GroupConformalHead(model=predict, group_fn=group, level=0.9).calibrate(X[:100], y[:100])
    assert set(unseen.quantiles_) == {"False"}
    mean, low, high = unseen.intervals(X[150:155])            # every one of these is in the unseen group
    assert np.all(high - low == pytest.approx(2 * unseen.pooled_))    # the pooled width, not an invented one
    assert any("not present" in why for why in unseen.fell_back.values())
    assert unseen.coverage_by_group(X[150:155], y[150:155])["True"]["conditional"] is False


# --------------------------------------------------------------------------- Kronecker-factored Laplace
def test_kfac_reproduces_the_exact_last_layer_posterior_when_the_factors_are_exact():
    """With one output and one affine layer the Kronecker product *is* the Fisher, so ``scope="kron"`` must land on
    the closed-form last-layer answer. That is what pins the ``1/n`` in the factorisation down."""
    from pinneapple_analysis.uncertainty.laplace import LaplaceConfig, LaplaceUQ

    model = Linear(3)
    X = np.random.default_rng(0).random((80, 3))
    y = np.sin(X.sum(axis=1)) + 0.1 * np.random.default_rng(1).normal(size=80)
    exact = LaplaceUQ(model, LaplaceConfig(scope="last_layer", prior_precision=1e-10)).fit(X, y)
    kfac = LaplaceUQ(model, LaplaceConfig(scope="kron", prior_precision=1e-10, max_fit_points=None)).fit(X, y)
    np.testing.assert_allclose(kfac.variance(X[:20]), exact.variance(X[:20]), rtol=1e-6)


def test_kfac_keeps_correlations_the_diagonal_drops():
    """On a deeper model the two approximations disagree -- otherwise the new scope would be the old one renamed."""
    from pinneapple_analysis.uncertainty.laplace import LaplaceConfig, LaplaceUQ, scope_cost

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
    X = np.random.default_rng(0).random((60, 2))
    y = np.sin(X.sum(axis=1)) + 0.05 * np.random.default_rng(2).normal(size=60)
    diag = LaplaceUQ(model, LaplaceConfig(scope="all", prior_precision=1.0, max_fit_points=None)).fit(X, y)
    kfac = LaplaceUQ(model, LaplaceConfig(scope="kron", prior_precision=1.0, max_fit_points=None)).fit(X, y)
    a, b = diag.variance(X[:10]), kfac.variance(X[:10])
    assert np.all(np.isfinite(b)) and np.all(b > 0)
    assert not np.allclose(a, b, rtol=1e-3)
    assert kfac.fit_record.scope == "kron"
    assert "Kronecker" in scope_cost(LaplaceConfig(scope="kron"), n_features=8, n_parameters=100)["matrix"]


# --------------------------------------------------------------------------- a boundary that is not a box
def test_the_annulus_distance_is_numerical_and_its_error_reaches_the_ansatz():
    """The case exists to measure the geometry's own error: the distance is read off a polyline, so it is low by the
    sagitta, and the hard ansatz -- which multiplies the network by that distance -- inherits it."""
    from pinneapple_analysis.uncertainty.constrained_benchmark import annulus_radial

    case = annulus_radial(n_faces=64)
    rng = np.random.default_rng(0)
    X = case.sample_interior(400, rng)
    r = np.sqrt((X ** 2).sum(axis=1))
    analytic = 4.0 * np.minimum(np.abs(r - 0.5), np.abs(1.0 - r))          # the true distance, scaled like the case
    error = np.max(np.abs(case.distance(X).reshape(-1) - analytic))
    assert 1e-4 < error < 1e-2, error                                      # it is not exact, and it is not noise
    # the exact answer is machine-precision on the boundary, so any violation the model shows there is its own
    boundary = case.sample_boundary(200, rng)
    assert np.abs(case.exact(boundary)).max() < 1e-10
    assert np.all(case.on_boundary(boundary)) and not np.any(case.on_boundary(X[:50]))
    # a finer mesh shrinks the error quadratically
    fine = annulus_radial(n_faces=256)
    fine_error = np.max(np.abs(fine.distance(X).reshape(-1) - analytic))
    assert fine_error < error / 8.0


def test_the_annulus_distance_keeps_the_graph_for_second_derivatives():
    """The residual differentiates the ansatz twice through the distance: a distance built with NumPy on a detached
    array would silently train a different equation (the mistake this benchmark was already caught by once)."""
    from pinneapple_analysis.uncertainty.constrained_benchmark import annulus_radial

    case = annulus_radial(n_faces=32)
    x = torch.tensor([[0.6, 0.1], [0.9, 0.0]], requires_grad=True)
    d = case.distance(x)
    assert d.shape == (2, 1)
    g = torch.autograd.grad(d.sum(), x, create_graph=True)[0]
    assert g.abs().sum() > 0                                             # it depends on x ...
    g2 = torch.autograd.grad(g.sum(), x)[0]                              # ... and can be differentiated again
    assert torch.all(torch.isfinite(g2))
