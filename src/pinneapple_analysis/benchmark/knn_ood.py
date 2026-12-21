"""Calibrated k-nearest-neighbour distance for validity.study(ood_score=...)."""
import numpy as np
from scipy.spatial import cKDTree


class KNNDomain:
    """Fit on training rows and calibrate on independent in-domain rows.

    All inputs are dictionaries of equally sized one-dimensional columns.
    Scores are standardized Euclidean distances, not error probabilities.
    """

    def __init__(self, train, calibration, *, k=3, quantile=0.95):
        self.names = tuple(train)
        if not self.names or not 0 < quantile <= 1:
            raise ValueError("Provide features and a quantile in (0, 1]")
        x = self._matrix(train)
        if not isinstance(k, int) or not 1 <= k <= len(x):
            raise ValueError("k must be between 1 and training size")
        self.k = k
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        if (self.scale == 0).any():
            raise ValueError("Remove constant columns or check them separately")
        self.tree = cKDTree((x - self.mean) / self.scale)
        self.threshold = float(np.quantile(self(calibration), quantile, method="higher"))

    def _matrix(self, columns):
        arrays = [np.atleast_1d(np.asarray(columns[name], dtype=float)) for name in self.names]
        if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Expected nonempty finite vectors")
        return np.column_stack(arrays)

    def __call__(self, points):
        x = (self._matrix(points) - self.mean) / self.scale
        return self.tree.query(x, k=[self.k])[0][:, 0]

    def outside(self, points):
        return self(points) > self.threshold
