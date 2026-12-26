"""RBF and ordinary Kriging surrogates with leave-one-out errors and outlier scores."""
from itertools import combinations_with_replacement

import numpy as np
from scipy.interpolate import RBFInterpolator

from pinneapple_data.co_kriging import GaussianProcess


def _check(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x must be (n, d) and y must be (n,) or (n, 1)")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite")
    if len(y) < 3:
        raise ValueError("need at least 3 samples")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("duplicate sites in x")
    if (np.ptp(x, axis=0) == 0).any():
        raise ValueError("an input column is constant")
    return x, y


def _check_query(x, d):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"query must have shape (m, {d}), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("query must be finite")
    return x


def _check_tail(x, degree):
    """The polynomial tail must stay full rank with any one sample left out."""
    if degree == -1:
        return
    cols = [np.prod(x[:, list(c)], axis=1)
            for k in range(degree + 1)
            for c in combinations_with_replacement(range(x.shape[1]), k)]
    P = np.column_stack(cols) if cols else np.empty((len(x), 0))
    for i in range(len(x)):
        if np.linalg.matrix_rank(np.delete(P, i, axis=0)) < P.shape[1]:
            raise ValueError("design is rank deficient for the polynomial tail")


def _span(x):
    s = np.ptp(x, axis=0)
    return np.where(s == 0, 1.0, s)


class RBFSurrogate:
    def __init__(self, x, y, kernel="thin_plate_spline", degree=1, epsilon=1.0):
        x, self.y = _check(x, y)
        self.lo, self.span = x.min(axis=0), _span(x)
        self.x = (x - self.lo) / self.span
        _check_tail(self.x, degree)
        self.kw = dict(kernel=kernel, degree=degree, epsilon=epsilon)
        self.model = RBFInterpolator(self.x, self.y, **self.kw)

    def predict(self, x):
        x = _check_query(x, len(self.lo))
        return self.model((x - self.lo) / self.span)

    def loo_errors(self):
        e = np.empty(len(self.y))
        for i in range(len(self.y)):
            m = np.arange(len(self.y)) != i
            fit = RBFInterpolator(self.x[m], self.y[m], **self.kw)
            e[i] = self.y[i] - fit(self.x[i:i + 1])[0]
        return e

    def outlier_scores(self):
        if np.ptp(self.y) == 0:
            return np.zeros(len(self.y))
        e = np.abs(self.loo_errors())
        return e / max(np.median(e), 1e-12)


class OrdinaryKriging:
    def __init__(self, x, y):
        x, y = _check(x, y)
        self.y = y
        self.gp = GaussianProcess().fit(x, y, scale=_span(x))
        self.x = self.gp._scaled(x)
        n = len(y)
        A = np.ones((n + 1, n + 1))
        nugget = self.gp.noise**2 + 1e-10 * self.gp.signal**2
        A[:n, :n] = self.gp._kernel(self.x, self.x) + nugget * np.eye(n)
        A[n, n] = 0.0
        self.B = np.linalg.inv(A)
        self.coef = self.B @ np.append(y, 0.0)

    def predict(self, x):
        x = _check_query(x, self.x.shape[1])
        k = self.gp._kernel(self.gp._scaled(x), self.x)
        return k @ self.coef[:-1] + self.coef[-1]

    def loo_errors(self):
        """LOO errors and predictive standard deviations (including the nugget).

        Hyperparameters are those fitted on the full data and are not refitted per fold,
        so this is a diagnostic, not fully refitted cross-validation.
        """
        d = np.diag(self.B)[:-1]
        return self.coef[:-1] / d, np.sqrt(1.0 / d)

    def outlier_scores(self):
        if np.ptp(self.y) == 0:
            return np.zeros(len(self.y))
        e, std = self.loo_errors()
        return np.abs(e) / std
