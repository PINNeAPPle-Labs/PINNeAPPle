"""Recalibration of a predictive interval that misses its nominal coverage.

A learned model reports ``(mean, std)`` and the interval ``mean +- z std`` covers, on new data, only ``c`` of the
truths instead of the nominal level. Two one-parameter helpers fix the *width* without touching the model, both
fitted on data the model was not trained on (a calibration split, never the test set):

``VarianceScaling``
    ``std' = s std`` with ``s = sqrt(mean(((y - mean) / std)^2))``: the maximum-likelihood scale of a Gaussian
    whose shape (how the width varies with the input) is taken from the model. Correct for a model that is
    uniformly over- or under-confident.

``TemperatureScaling``
    ``std' = T std`` with ``T`` the scale that minimises the pinball (quantile) loss of the interval at its nominal
    level on the calibration set. For heteroscedastic widths that optimum is the width-weighted quantile of the
    standardised residuals, ``T = Q_level(|y - mean| / (z std))`` with weights ``std`` (see
    :func:`weighted_quantile` and the derivation in :meth:`TemperatureScaling.fit`), so a point whose interval was
    narrow carries less weight than a wide one. It is the regression analogue of the softmax temperature of
    Guo et al. (2017): it only rescales the predictive distribution, it cannot add information.

Both are reported as objects that can be applied, printed and stored next to the model (``to_dict`` /
``from_dict``); ``recalibrate(kind, ...)`` fits one by name. The measured coverage before and after the
recalibration comes from :func:`pinneapple_analysis.uncertainty.calibration.CalibrationMetrics` or from
``pinneapple_lab.uq.coverage`` -- the helpers here never claim coverage, they only change the width that is then
measured.

References
----------
Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate Uncertainties for Deep Learning Using Calibrated Regression.
ICML. -- recalibrating the predictive distribution on a held-out set, as done here.

Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML. --
temperature scaling for classification, of which :class:`TemperatureScaling` is the regression form.

Koenker, R. & Bassett, G. (1978). Regression Quantiles. Econometrica 46(1) 33-50. -- the pinball loss whose
minimiser defines the temperature.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "VarianceScaling",
    "TemperatureScaling",
    "recalibrate",
    "weighted_quantile",
    "CALIBRATORS",
]

CALIBRATORS = {"variance": "VarianceScaling", "temperature": "TemperatureScaling"}


def _arrays(mean: Any, y: Any, std: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 column arrays of ``mean``, ``y`` and ``std``; one clear error each for a mismatched shape, a
    non-finite value and a width that is not positive (a zero width cannot be scaled: it stays zero)."""
    out = []
    for name, v in (("mean", mean), ("y", y), ("std", std)):
        a = v.detach().cpu().numpy() if hasattr(v, "detach") else v
        a = np.asarray(a, dtype=float).reshape(-1)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} contains NaN or infinite values")
        out.append(a)
    n = {a.size for a in out}
    if len(n) != 1:
        raise ValueError(f"mean, y and std must have the same number of values; got {[a.size for a in out]}")
    if out[0].size == 0:
        raise ValueError("recalibration needs at least one calibration point")
    if np.any(out[2] <= 0):
        raise ValueError("std must be strictly positive on the calibration set (a zero-width interval cannot be "
                         "rescaled); drop those points or use a strictly positive predictive std")
    return out[0], out[1], out[2]


def weighted_quantile(values: Any, weights: Any, q: float) -> float:
    """The ``q``-quantile of ``values`` with weights ``weights`` (both 1-D, same length): the smallest value whose
    cumulative weight reaches ``q`` of the total, i.e. the step-function inverse CDF. Deterministic and exact for
    step losses such as the pinball loss, where an interpolated quantile is not the minimiser."""
    v = np.asarray(values, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if v.size != w.size or v.size == 0:
        raise ValueError(f"values and weights must be non-empty and of the same length; got {v.size}, {w.size}")
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1]; got {q}")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be non-negative and not all zero")
    order = np.argsort(v, kind="stable")
    cum = np.cumsum(w[order])
    i = int(np.searchsorted(cum, q * cum[-1], side="left"))
    return float(v[order][min(i, v.size - 1)])


@dataclass
class VarianceScaling:
    """Multiply the predictive standard deviation by one factor fitted on a calibration set.

    ``factor = sqrt(mean(((y - mean) / std)^2))``: the scale that maximises the Gaussian likelihood of the
    calibration residuals when the shape of the width is kept (the same optimum as the ``s`` in
    ``N(mu, s^2 sigma^2)``). ``factor > 1`` widens an over-confident model, ``factor < 1`` sharpens an
    under-confident one.
    """
    factor: float | None = None
    n_cal: int = 0

    def fit(self, mean: Any, y: Any, std: Any) -> VarianceScaling:
        m, t, s = _arrays(mean, y, std)
        self.factor = float(np.sqrt(np.mean(((t - m) / s) ** 2)))
        self.n_cal = int(m.size)
        return self

    def __post_init__(self) -> None:
        if self.factor is not None and not self.factor > 0:
            raise ValueError(f"factor must be strictly positive; got {self.factor}")

    def scale(self, std: Any) -> np.ndarray:
        """The recalibrated standard deviation of the given raw one."""
        if self.factor is None:
            raise RuntimeError("fit the calibrator on a calibration set first")
        a = np.asarray(std, dtype=float)
        return a * self.factor

    def apply(self, mean: Any, std: Any) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, std)`` with the width rescaled (the mean is not moved: a calibration set cannot correct a bias)."""
        return np.asarray(mean, dtype=float), self.scale(std)

    def to_dict(self) -> dict:
        return {"kind": "variance", "factor": self.factor, "n_cal": self.n_cal}

    @classmethod
    def from_dict(cls, d: dict) -> VarianceScaling:
        return cls(factor=None if d.get("factor") is None else float(d["factor"]), n_cal=int(d.get("n_cal", 0)))

    def __repr__(self) -> str:  # pragma: no cover
        f = "not fitted" if self.factor is None else f"factor={self.factor:.4g}, n_cal={self.n_cal}"
        return f"VarianceScaling({f})"


@dataclass
class TemperatureScaling:
    """Multiply the predictive standard deviation by one temperature fitted to the interval's nominal level.

    Minimising the pinball loss ``sum_i rho_level(|y_i - mean_i| - T z std_i)`` over ``T > 0`` gives
    ``dLoss/dT = z sum_i std_i (1{...} - level) = 0``, i.e. ``sum_{u_i <= T} std_i = level sum_i std_i`` with
    ``u_i = |y_i - mean_i| / (z std_i)``: the level-quantile of the standardised residuals weighted by the model's
    own width. Points whose interval was wide count more than points whose interval was narrow, which is what a
    heteroscedastic model needs (``VarianceScaling`` weights them all equally).
    """
    temperature: float | None = None
    level: float = 0.9
    n_cal: int = 0

    def fit(self, mean: Any, y: Any, std: Any, level: float | None = None) -> TemperatureScaling:
        if level is not None:
            self.level = float(level)
        if not 0.0 < self.level < 1.0:
            raise ValueError(f"level must be in (0, 1); got {self.level}")
        m, t, s = _arrays(mean, y, std)
        from scipy.stats import norm
        z = float(norm.ppf(0.5 + self.level / 2.0))              # two-sided: the central `level` interval
        u = np.abs(t - m) / (z * s)
        self.temperature = weighted_quantile(u, s, self.level)
        self.n_cal = int(m.size)
        return self

    def __post_init__(self) -> None:
        if self.temperature is not None and not self.temperature > 0:
            raise ValueError(f"temperature must be strictly positive; got {self.temperature}")

    def scale(self, std: Any) -> np.ndarray:
        if self.temperature is None:
            raise RuntimeError("fit the calibrator on a calibration set first")
        return np.asarray(std, dtype=float) * self.temperature

    def apply(self, mean: Any, std: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(mean, dtype=float), self.scale(std)

    def to_dict(self) -> dict:
        return {"kind": "temperature", "temperature": self.temperature, "level": self.level, "n_cal": self.n_cal}

    @classmethod
    def from_dict(cls, d: dict) -> TemperatureScaling:
        return cls(temperature=None if d.get("temperature") is None else float(d["temperature"]),
                   level=float(d.get("level", 0.9)), n_cal=int(d.get("n_cal", 0)))

    def __repr__(self) -> str:  # pragma: no cover
        t = "not fitted" if self.temperature is None else f"T={self.temperature:.4g}, level={self.level:g}"
        return f"TemperatureScaling({t}, n_cal={self.n_cal})"


def recalibrate(kind: str, mean: Any, y: Any, std: Any, level: float = 0.9) -> VarianceScaling | TemperatureScaling:
    """Fit ``kind`` (``"variance"`` or ``"temperature"``) on ``(mean, y, std)`` of a calibration set and return the
    fitted calibrator (``.scale(std)`` on the model's width, ``.apply(mean, std)`` for both arrays)."""
    if kind == "variance":
        return VarianceScaling().fit(mean, y, std)
    if kind == "temperature":
        return TemperatureScaling(level=level).fit(mean, y, std)
    raise ValueError(f"unknown calibrator {kind!r}; use one of {sorted(CALIBRATORS)}")
