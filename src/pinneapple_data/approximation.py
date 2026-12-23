"""RBF and ordinary Kriging surrogates with leave-one-out errors and outlier scores."""
import numpy as np
from scipy.interpolate import RBFInterpolator

from pinneapple_data.co_kriging import GaussianProcess


def _span(x):
    s = np.ptp(x, axis=0)
    return np.where(s == 0, 1.0, s)


class RBFSurrogate:
    def __init__(self, x, y, kernel="thin_plate_spline", degree=1, epsilon=1.0):
        x, self.y = np.asarray(x, float), np.asarray(y, float).ravel()
        self.lo, self.span = x.min(axis=0), _span(x)
        self.x = (x - self.lo) / self.span
        self.kw = dict(kernel=kernel, degree=degree, epsilon=epsilon)
        self.model = RBFInterpolator(self.x, self.y, **self.kw)

    def predict(self, x):
        return self.model((np.asarray(x, float) - self.lo) / self.span)

    def loo_errors(self):
        e = np.empty(len(self.y))
        for i in range(len(self.y)):
            m = np.arange(len(self.y)) != i
            fit = RBFInterpolator(self.x[m], self.y[m], **self.kw)
            e[i] = self.y[i] - fit(self.x[i:i + 1])[0]
        return e

    def outlier_scores(self):
        e = np.abs(self.loo_errors())
        return e / max(np.median(e), 1e-12)


class OrdinaryKriging:
    def __init__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float).ravel()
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
        k = self.gp._kernel(self.gp._scaled(x), self.x)
        return k @ self.coef[:-1] + self.coef[-1]

    def loo_errors(self):
        """Errors and standard deviations, hyperparameters held fixed."""
        d = np.diag(self.B)[:-1]
        return self.coef[:-1] / d, np.sqrt(1.0 / d)

    def outlier_scores(self):
        e, std = self.loo_errors()
        return np.abs(e) / std
