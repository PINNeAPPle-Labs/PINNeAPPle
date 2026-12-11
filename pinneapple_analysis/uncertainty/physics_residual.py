"""Uncertainty read off the physics residual: a PINN's own PDE residual as the local scale of its error.

Why this module exists
----------------------
Every other estimator in :mod:`pinneapple_analysis.uncertainty` treats the network as a black box. A
physics-informed network is not one: it hands back, at every point, the amount by which its answer fails to satisfy
the equation -- ``r(x) = N[u](x)`` for the operator ``N`` of the PDE. That number is *free* (one extra autograd
pass, no retraining, no extra models) and it is *local*: it is large where the network is fighting the physics,
which is where its error tends to be large too.

This module turns it into an interval without pretending the relation is exact. The residual is a **scale**, not a
standard deviation, so the constant that maps one to the other is calibrated where the truth is known:

    s(x) = |r(x)| + eps * median_x |r(x)|            (the floor keeps s finite where r vanishes)
    q    = the split-conformal quantile of |y - f(x)| / s(x)  on a held-out calibration split
    I(x) = [f(x) - q s(x), f(x) + q s(x)]

The floor matters and is not cosmetic. A hard-constrained ansatz makes the model satisfy its boundary condition
exactly, so on the boundary the *constraint* residual is identically zero -- a scale of zero there would make every
score infinite. ``eps`` (default ``1e-2`` of the median residual) keeps the scale positive while leaving it an order
of magnitude below the interior scale, which is the behaviour one wants: the estimator still says "less uncertain
here", just not "infinitely certain".

What this estimator is *not*: it is not an a-posteriori error bound. For a linear SPD problem a genuine one exists
and is computed elsewhere in this package
(:func:`pinneapple_analysis.uncertainty.residual_bound.energy_error_bound`, ``||e||_E <= ||r||_{V*}``); that bound
needs the operator and the dual norm, which a black-box residual function does not provide. Conformal calibration
of the residual scale is the honest substitute: distribution-free marginal coverage in exchange for no per-point
guarantee.

References
----------
Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). *Physics-informed neural networks*. J. Comput. Phys. 378.

Angelopoulos, A. N. & Bates, S. (2022). *A Gentle Introduction to Conformal Prediction and Distribution-Free
Uncertainty Quantification*. arXiv:2107.07511 (split conformal, exchangeability).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.conformal import conformal_quantile

__all__ = ["residual_magnitude", "ResidualScaleConfig", "ResidualScaleHead", "residual_scale_study"]


def _col(a: Any) -> np.ndarray:
    a = np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=np.float64)
    return a.reshape(-1)


def residual_magnitude(residual_fn: Callable[[np.ndarray], Any], X: Any) -> np.ndarray:
    """``|r(x)|`` at every point of ``X``, from any callable that maps a batch of inputs to its residuals.

    One entry per row of ``X`` (a multi-field residual is reduced by its Euclidean norm, so the scale is the total
    amount of physics the point violates rather than one arbitrary component of it).
    """
    Xa = np.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X, dtype=np.float64)
    r = np.asarray(residual_fn(Xa), dtype=np.float64)
    r = r.reshape(Xa.shape[0], -1)
    return np.sqrt(np.sum(r ** 2, axis=1))


@dataclass(frozen=True)
class ResidualScaleConfig:
    """The floor that keeps the residual scale positive, and the miscoverage the interval targets.

    ``floor_ratio`` is ``eps`` of the module docstring: the scale is never smaller than this fraction of the median
    residual over the calibration split. ``0.0`` disables the floor, which is only sound when the residual vanishes
    nowhere.
    """
    alpha: float = 0.1
    floor_ratio: float = 1e-2

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {self.alpha}")
        if self.floor_ratio < 0:
            raise ValueError(f"floor_ratio must be >= 0; got {self.floor_ratio}")


@dataclass
class ResidualScaleHead:
    """Conformally calibrated, residual-proportional predictive intervals for a trained physics model.

    ``predict`` is the point estimate (``X -> (n,)`` or ``(n, 1)``); ``residual_fn`` is ``X -> residuals``. Call
    :meth:`fit` on a held-out split, then :meth:`mean_std` / :meth:`intervals` on anything.

    ``std`` is the conformal half-width converted to a Gaussian-equivalent standard deviation
    (``q s(x) / z(level)``) so that an NLL or a PIT computed against a Gaussian uses the width the interval actually
    has; :meth:`intervals` is the conformal interval itself and does **not** rescale with ``level`` -- the width was
    fixed at ``1 - alpha`` when it was fitted, and silently re-deriving a different level from it would report a
    guarantee that was never calibrated.
    """

    predict: Callable[[Any], Any]
    residual_fn: Callable[[np.ndarray], Any]
    config: ResidualScaleConfig = field(default_factory=ResidualScaleConfig)
    n_fit_points: int = 0
    q: float | None = None
    floor: float = 0.0
    fit_time_s: float = 0.0
    name: str = "physics residual"

    @property
    def level(self) -> float:
        return 1.0 - self.config.alpha

    def scale(self, X: Any) -> np.ndarray:
        """``s(x) = |r(x)| + floor``, the local scale the interval is proportional to."""
        if self.q is None:
            raise RuntimeError("call fit(X_cal, y_cal) before asking for a scale")
        return residual_magnitude(self.residual_fn, X) + self.floor

    def fit(self, X_cal: Any, y_cal: Any) -> ResidualScaleHead:
        """Calibrate ``q`` on ``(X_cal, y_cal)``: one forward pass plus one residual evaluation, no retraining."""
        t0 = time.perf_counter()
        Xc = np.asarray(X_cal.detach().cpu().numpy() if hasattr(X_cal, "detach") else X_cal, dtype=np.float64)
        yc = _col(y_cal)
        if Xc.shape[0] != yc.size:
            raise ValueError(f"X_cal has {Xc.shape[0]} rows but y_cal has {yc.size} values")
        r = residual_magnitude(self.residual_fn, Xc)
        self.floor = float(self.config.floor_ratio * np.median(r)) if r.size else 0.0
        s = r + self.floor
        if np.any(s <= 0):
            raise ValueError("the residual is identically zero and no floor is set: the scale cannot be formed; "
                             "raise config.floor_ratio above zero")
        err = np.abs(yc - _col(self.predict(Xc)))
        scores = err / s
        self.q = conformal_quantile(np.asarray(scores, dtype=np.float64), self.config.alpha)
        self.n_fit_points = int(Xc.shape[0])
        self.fit_time_s = time.perf_counter() - t0
        return self

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Point estimate and Gaussian-equivalent standard deviation of the conformal interval."""
        from scipy.stats import norm
        z = float(norm.ppf(0.5 + self.level / 2.0))
        mean = _col(self.predict(X))
        width = self.q * self.scale(X)
        return mean, width / z

    def intervals(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mean, lower, upper)`` of the conformal interval calibrated at ``1 - alpha``."""
        mean = _col(self.predict(X))
        half = self.q * self.scale(X)
        return mean, mean - half, mean + half

    def coverage(self, X: Any, y: Any) -> float:
        """Fraction of ``y`` inside the calibrated interval (measure it on data the fit never saw)."""
        _, lo, hi = self.intervals(X)
        t = _col(y)
        return float(np.mean((t >= lo) & (t <= hi)))

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.name, "alpha": self.config.alpha, "floor_ratio": self.config.floor_ratio,
                "q": self.q, "floor": self.floor, "n_fit_points": self.n_fit_points, "fit_time_s": self.fit_time_s}


def residual_scale_study(y_cal: Any, pred_cal: Any, res_cal: Any, y_test: Any, pred_test: Any, res_test: Any, *,
                         alpha: float = 0.1, floor_ratio: float = 1e-2) -> dict[str, Any]:
    """The same construction on arrays alone (no model, no torch): scores, ``q``, coverage and width on a test split.

    Useful when the residual was produced by an external solver's error indicator rather than by a PINN.
    """
    r_cal, r_test = _col(res_cal), _col(res_test)
    floor = float(floor_ratio * np.median(np.abs(r_cal)))
    s_cal, s_test = np.abs(r_cal) + floor, np.abs(r_test) + floor
    q = conformal_quantile(np.abs(_col(y_cal) - _col(pred_cal)) / s_cal, alpha)
    half = q * s_test
    pt, yt = _col(pred_test), _col(y_test)
    covered = np.abs(yt - pt) <= half
    return {"alpha": alpha, "q": q, "floor": floor, "n_cal": int(s_cal.size), "n_test": int(s_test.size),
            "coverage": float(covered.mean()), "mean_width": float(np.mean(2 * half)),
            "median_width": float(np.median(2 * half))}
