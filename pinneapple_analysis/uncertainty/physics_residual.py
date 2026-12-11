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

    s(x) = rho(x) |r(x)| + w_bc |u(x) - g(x)| + eps * median_x |r(x)|
    q    = the split-conformal quantile of |y - f(x)| / s(x)  on a held-out calibration split
    I(x) = [f(x) - q s(x), f(x) + q s(x)]

The floor matters and is not cosmetic. A hard-constrained ansatz makes the model satisfy its boundary condition
exactly, so on the boundary the *constraint* residual is identically zero -- a scale of zero there would make every
score infinite. ``eps`` (default ``1e-2`` of the median residual) keeps the scale positive while leaving it an order
of magnitude below the interior scale, which is the behaviour one wants: the estimator still says "less uncertain
here", just not "infinitely certain".

The two other terms are what a constraint needs, and they answer two opposite failures measured in
``constrained_benchmark`` (see ``docs/dev/UQ_RESTRICOES.md``):

``w_bc |u(x) - g(x)|``
    On a **soft**-constrained model the penalty leaves an error where the condition is imposed, and the equation
    residual does not see it: the interval is as narrow at the wall as in the middle of the field, and the measured
    boundary coverage on the 2-D case was 0.540-0.603 at a 0.90 level. The violation is computable without the
    solution -- ``g`` is the datum, not the truth -- and ``w_bc`` is chosen on the calibration split
    (:func:`select_boundary_weight`), never guessed.
``rho(x) = a(x) / median a``
    On a **hard** model the opposite happens: ``|r|`` is *largest* at the wall, precisely because the ansatz imposes
    the value there and not the equation, so the scale pointed at the points the model reproduces exactly
    (``w_bnd/w = 3.47``, the worst NLL in the benchmark). Multiplying by the distance function of the ansatz says
    where the network is still responsible for the equation; where ``a`` vanishes it is not.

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

__all__ = ["residual_magnitude", "ResidualScaleConfig", "ResidualScaleHead", "residual_scale_study",
           "select_boundary_weight"]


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
    """The floor that keeps the residual scale positive, the miscoverage the interval targets, and how the
    constraint enters the scale.

    ``floor_ratio`` is ``eps`` of the module docstring: the scale is never smaller than this fraction of the median
    residual over the calibration split. ``0.0`` disables the floor, which is only sound when the residual vanishes
    nowhere.

    ``boundary_weight`` is ``w_bc``: how much the model's violation of its boundary condition counts next to the
    equation residual. ``"auto"`` chooses it on the calibration split by minimising the mean interval width (the
    coverage is held by the conformal quantile whatever ``w_bc`` is, so width is the only free criterion); a float
    fixes it. It does nothing without a ``violation_fn`` on the head.
    """
    alpha: float = 0.1
    floor_ratio: float = 1e-2
    boundary_weight: float | str = "auto"
    #: Multiples of ``median|r| / median(|u - g|)`` the automatic ``w_bc`` is searched over; ``0.0`` is the scale
    #: without the constraint term, so the search can always fall back to today's behaviour.
    boundary_grid: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {self.alpha}")
        if self.floor_ratio < 0:
            raise ValueError(f"floor_ratio must be >= 0; got {self.floor_ratio}")
        if not (isinstance(self.boundary_weight, str) and self.boundary_weight == "auto") \
                and not isinstance(self.boundary_weight, (int, float)):
            raise ValueError(f"boundary_weight must be a number or 'auto'; got {self.boundary_weight!r}")
        if isinstance(self.boundary_weight, (int, float)) and self.boundary_weight < 0:
            raise ValueError(f"boundary_weight must be >= 0; got {self.boundary_weight}")
        if not any(float(r) == 0.0 for r in self.boundary_grid):
            raise ValueError("boundary_grid must contain 0.0, so the search can fall back to the scale that does "
                             "not use the constraint")


def select_boundary_weight(residual: Any, violation: Any, error: Any, *, q: float,
                           alpha: float = 0.1, floor: float = 0.0,
                           grid: tuple[float, ...] = ResidualScaleConfig().boundary_grid) -> tuple[float, float]:
    """The smallest ``w_bc`` that reaches the nominal coverage on the constraint split, and the coverage it reaches.

    ``residual`` is ``|r(x)|``, ``violation`` is ``|u(x) - g(x)|`` and ``error`` is ``|y - f(x)|`` on points where
    the constraint is imposed. ``q`` is the conformal quantile the scale already has from the calibration split --
    the interval is ``q s(x)``, so raising ``w_bc`` widens the interval wherever the constraint is violated and
    nowhere else.

    The criterion is coverage first and width second, not the other way round. Minimising ``mean(q s)`` over the
    constraint split is degenerate: the points that carry the violation are the points that would grow, so the
    minimum is always ``w_bc = 0`` unless the interior is allowed to shrink -- which it cannot, its width is what the
    quantile fixed. Coverage is what the constant-width interval is failing at, so coverage is what picks ``w_bc``:
    the smallest one on the grid whose interval covers at least ``1 - alpha`` of the constraint split. If ``w_bc =
    0`` already covers it, the answer is ``0.0`` and nothing changes.

    The grid is scaled by ``median|r| / median(|u - g| > 0)``, so the candidates are dimensionless multiples of the
    two quantities rather than numbers tied to this problem's units.
    """
    r = np.abs(np.asarray(residual, dtype=np.float64).reshape(-1))
    v = np.abs(np.asarray(violation, dtype=np.float64).reshape(-1))
    e = np.abs(np.asarray(error, dtype=np.float64).reshape(-1))
    if not (r.size == v.size == e.size):
        raise ValueError(f"residual, violation and error must have the same length; got {r.size}, {v.size}, {e.size}")
    if not r.size:
        return 0.0, float("nan")
    target = 1.0 - alpha
    positive = v[v > 0]
    base = float(np.median(r) / np.median(positive)) if positive.size and np.median(positive) > 0 else 0.0

    def coverage(w: float) -> float:
        s = r + w * v + floor
        return float(np.mean(e <= q * s)) if np.all(s > 0) else 0.0

    if base <= 0:                                    # the violation is identically zero: the term cannot inform
        return 0.0, coverage(0.0)
    best_w, best_cov = 0.0, coverage(0.0)
    if best_cov >= target:
        return best_w, best_cov
    for ratio in sorted(float(g) for g in grid):
        w = base * ratio
        cov = coverage(w)
        if cov > best_cov:
            best_w, best_cov = w, cov
        if cov >= target:
            return best_w, best_cov
    return best_w, best_cov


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

    Two optional callables make the scale know about the constraint:

    ``violation_fn``
        ``X -> |u(x) - g(x)|``, how much the model violates the data it was given, zero where no constraint is
        imposed. This is what the scale lacks on a **soft**-constrained model: the penalty leaves a boundary error
        and the equation residual does not see it, so the interval stays as narrow at the wall as in the middle of
        the field.
    ``ansatz_scale``
        ``X -> a(x)``, the distance function of a **hard** ansatz ``u = a(x) net(x) + c(x)``. It multiplies the
        residual term, because where ``a`` vanishes the network is not responsible for the equation any more -- the
        condition is imposed instead. Without it the scale counts the large equation residual at the wall as
        uncertainty, on the very points the model reproduces exactly.
    """

    predict: Callable[[Any], Any]
    residual_fn: Callable[[np.ndarray], Any]
    config: ResidualScaleConfig = field(default_factory=ResidualScaleConfig)
    violation_fn: Callable[[np.ndarray], Any] | None = None
    ansatz_scale: Callable[[np.ndarray], Any] | None = None
    n_fit_points: int = 0
    q: float | None = None
    floor: float = 0.0
    boundary_weight: float = 0.0
    fit_time_s: float = 0.0
    name: str = "physics residual"
    _scale_norm: float = field(default=1.0, repr=False)
    _violation_norm: float = field(default=1.0, repr=False)

    @property
    def level(self) -> float:
        return 1.0 - self.config.alpha

    def _share(self, X: np.ndarray) -> np.ndarray:
        """``rho(x)``: the fraction of the equation the network is responsible for at ``x`` (1 without an ansatz)."""
        if self.ansatz_scale is None:
            return np.ones(X.shape[0], dtype=np.float64)
        a = np.abs(_col(self.ansatz_scale(X)))
        return a / self._scale_norm

    def _violation(self, X: np.ndarray) -> np.ndarray:
        if self.violation_fn is None:
            return np.zeros(X.shape[0], dtype=np.float64)
        return np.abs(_col(self.violation_fn(X)))

    def _scale_of(self, r: np.ndarray, share: np.ndarray, v: np.ndarray, weight: float) -> np.ndarray:
        return share * r + weight * v + self.floor

    def scale(self, X: Any) -> np.ndarray:
        """``s(x) = rho(x)|r(x)| + w_bc |u(x) - g(x)| + floor``, the local scale the interval is proportional to."""
        if self.q is None:
            raise RuntimeError("call fit(X_cal, y_cal) before asking for a scale")
        Xa = np.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X, dtype=np.float64)
        return self._scale_of(residual_magnitude(self.residual_fn, Xa), self._share(Xa), self._violation(Xa),
                              self.boundary_weight)

    def fit(self, X_cal: Any, y_cal: Any, *, X_constraint: Any = None,
            y_constraint: Any = None) -> ResidualScaleHead:
        """Calibrate ``w_bc`` and ``q``: one forward pass plus one residual evaluation, no retraining.

        ``(X_cal, y_cal)`` is the split the conformal quantile is computed on, and it is the population the marginal
        guarantee is about. ``(X_constraint, y_constraint)`` is an *optional* extra split that is used for one thing
        only -- choosing ``w_bc`` -- and never enters the quantile. That separation is deliberate: the violation
        ``|u - g|`` exists only where a constraint is imposed, so the split that can inform ``w_bc`` is not drawn
        from the same distribution as an interior test set, and letting it into the quantile would silently change
        what the interval covers. When it is not given, the calibration split itself is used for both.
        """
        t0 = time.perf_counter()
        Xc = np.asarray(X_cal.detach().cpu().numpy() if hasattr(X_cal, "detach") else X_cal, dtype=np.float64)
        yc = _col(y_cal)
        if Xc.shape[0] != yc.size:
            raise ValueError(f"X_cal has {Xc.shape[0]} rows but y_cal has {yc.size} values")
        r = residual_magnitude(self.residual_fn, Xc)
        self.floor = float(self.config.floor_ratio * np.median(r)) if r.size else 0.0
        if self.ansatz_scale is not None:
            a = np.abs(_col(self.ansatz_scale(Xc)))
            # the median of the *positive* values: a split that is half boundary would otherwise have a median of
            # zero and no way to scale the ansatz factor
            positive = a[a > 0]
            self._scale_norm = float(np.median(positive)) if positive.size else 0.0
            if self._scale_norm <= 0:
                raise ValueError("the ansatz scale is identically zero on the calibration split, so it cannot say "
                                 "where the network is responsible for the equation; check the distance function")
        err = np.abs(yc - _col(self.predict(Xc)))
        share = self._share(Xc)
        v = self._violation(Xc)
        s0 = self._scale_of(r, share, v, 0.0)
        if np.any(s0 <= 0):
            raise ValueError("the residual is identically zero and no floor is set: the scale cannot be formed; "
                             "raise config.floor_ratio above zero")
        # pass 1: the quantile without the constraint term, which is what a candidate w_bc is judged against
        q0 = conformal_quantile(np.asarray(err / s0, dtype=np.float64), self.config.alpha)
        weight = self.config.boundary_weight
        if isinstance(weight, str):                      # "auto"
            weight = 0.0
            if self.violation_fn is not None:
                if X_constraint is None:
                    r_w, v_w, err_w = r, v, err
                else:
                    Xw = np.asarray(X_constraint.detach().cpu().numpy() if hasattr(X_constraint, "detach")
                                    else X_constraint, dtype=np.float64)
                    r_w = residual_magnitude(self.residual_fn, Xw)
                    v_w = self._violation(Xw)
                    err_w = np.abs(_col(y_constraint) - _col(self.predict(Xw)))
                weight, _ = select_boundary_weight(r_w, v_w, err_w, q=q0, alpha=self.config.alpha,
                                                   floor=self.floor, grid=self.config.boundary_grid)
        self.boundary_weight = float(weight)
        # pass 2: the quantile of the scale that will actually be used (identical to q0 whenever the calibration
        # split carries no violation, which is the common case: the term exists only where a constraint is imposed)
        s = self._scale_of(r, share, v, self.boundary_weight)
        if np.any(s <= 0):
            raise ValueError("the scale is zero on the calibration split: both the residual and the violation "
                             "vanish; raise config.floor_ratio above zero")
        self.q = conformal_quantile(np.asarray(err / s, dtype=np.float64), self.config.alpha)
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
                "q": self.q, "floor": self.floor, "n_fit_points": self.n_fit_points, "fit_time_s": self.fit_time_s,
                "boundary_weight": self.boundary_weight, "uses_violation": self.violation_fn is not None,
                "uses_ansatz_scale": self.ansatz_scale is not None}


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
