import numpy as np
import pytest

from pinneapple_data.approximation import OrdinaryKriging, RBFSurrogate


def _design(n, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, (n, 2))


@pytest.mark.parametrize("kernel", ["thin_plate_spline", "multiquadric"])
def test_rbf_reproduces_linear_tail(kernel):
    def f(x):
        return 2 + 3 * x[:, 0] - x[:, 1]

    x, q = _design(20), _design(50, seed=1)
    model = RBFSurrogate(x, f(x), kernel=kernel, degree=1)
    np.testing.assert_allclose(model.predict(q), f(q), atol=1e-8)


def test_kriging_loo_matches_refits():
    x = _design(12)
    y = np.sin(2 * x[:, 0]) + x[:, 1] ** 2
    model = OrdinaryKriging(x, y)
    gp, z = model.gp, model.x
    nugget = gp.noise**2 + 1e-10 * gp.signal**2

    expected, expected_std = [], []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        n = m.sum()
        A = np.ones((n + 1, n + 1))
        A[:n, :n] = gp._kernel(z[m], z[m]) + nugget * np.eye(n)
        A[n, n] = 0.0
        coef = np.linalg.solve(A, np.append(y[m], 0.0))
        k = gp._kernel(z[i:i + 1], z[m])
        expected.append(y[i] - (k @ coef[:-1] + coef[-1])[0])
        rhs = np.append(k[0], 1.0)
        var = gp.signal**2 + nugget - rhs @ np.linalg.solve(A, rhs)
        expected_std.append(np.sqrt(var))

    np.testing.assert_allclose(model.loo_errors()[0], expected, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(model.loo_errors()[1], expected_std, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("cls", [RBFSurrogate, OrdinaryKriging])
def test_corrupted_sample_ranks_first(cls):
    x = _design(30)
    y = np.sin(2 * x[:, 0]) + x[:, 1] ** 2
    bad = int(np.argmin((x**2).sum(axis=1)))  # most central point
    y[bad] += 5.0
    assert np.argmax(cls(x, y).outlier_scores()) == bad


@pytest.mark.parametrize("cls", [RBFSurrogate, OrdinaryKriging])
def test_bad_designs_and_constant_response(cls):
    x = _design(10)
    y = x[:, 0].copy()
    with pytest.raises(ValueError, match="duplicate"):
        cls(np.vstack([x, x[:1]]), np.append(y, y[0]))
    y[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cls(x, y)
    assert np.all(cls(x, np.ones(10)).outlier_scores() == 0)


def test_rbf_rejects_collinear_design():
    t = np.linspace(0, 1, 8)
    with pytest.raises(ValueError, match="rank deficient"):
        RBFSurrogate(np.column_stack([t, t]), t)


@pytest.mark.parametrize("cls", [RBFSurrogate, OrdinaryKriging])
def test_query_validation(cls):
    x = _design(10)
    model = cls(x, x[:, 0])
    for bad in (np.zeros((3, 1)), np.zeros((3, 3)), np.zeros(2)):
        with pytest.raises(ValueError, match="shape"):
            model.predict(bad)
    with pytest.raises(ValueError, match="finite"):
        model.predict([[np.nan, 0.0]])


@pytest.mark.parametrize("cls", [RBFSurrogate, OrdinaryKriging])
def test_one_target_per_row(cls):
    x = _design(30)
    cls(x, x[:, :1])
    with pytest.raises(ValueError, match="y must be"):
        cls(x, x[:, 0].reshape(2, 15))


def test_rbf_without_tail():
    x = _design(10)
    model = RBFSurrogate(x, x[:, 0], kernel="gaussian", degree=-1)
    assert np.isfinite(model.predict(x)).all()
    assert np.isfinite(model.outlier_scores()).all()
