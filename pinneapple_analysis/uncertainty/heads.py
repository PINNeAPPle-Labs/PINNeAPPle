"""One interface for the uncertainty of a learned model: ``(mean, std)`` whatever estimate is behind it.

``MeanStdHead`` is the contract every head satisfies::

    head.mean_std(X)            -> (mean, std)        # float64 NumPy arrays, one value and one width per element
    head.intervals(X)           -> (mean, lower, upper)  # central `head.level` interval

``build_head(method, ...)`` builds the head of one method; ``mean_std(model, X, method=...)`` builds and runs it in
one call. Four methods, each already implemented elsewhere in :mod:`pinneapple_analysis.uncertainty` and only
adapted here (no second implementation, no new estimator):

``"ensemble"`` (:class:`EnsembleHead`)
    Deep ensemble (Lakshminarayanan et al. 2017): the spread of the members around their mean, through
    :class:`~pinneapple_analysis.uncertainty.ensemble.EnsembleUQ`. Epistemic only -- with one member there is no
    spread to measure, so two or more are required.

``"mc_dropout"`` (:class:`MCDropoutHead`)
    Monte Carlo dropout (Gal & Ghahramani 2016) through
    :class:`~pinneapple_analysis.uncertainty.mc_dropout.MCDropoutWrapper`.

``"conformal"`` (:class:`ConformalHead`)
    Split conformal prediction with the finite-sample quantile of
    :func:`~pinneapple_analysis.uncertainty.conformal.conformal_quantile` (the ``ceil((n + 1)(1 - alpha))``-th
    smallest score, **not** a Gaussian quantile). The head returns ``std = q / z`` -- an effective Gaussian width
    that reproduces the conformal half-width ``q`` -- and :meth:`ConformalHead.intervals` returns the conformal
    interval itself, which is the one with the distribution-free guarantee.

``"gp"`` (:class:`GPHead`)
    A Gaussian process's own posterior standard deviation (reported by the GP, never assumed here); works with
    any object whose ``predict`` takes ``return_std=True`` (``ParametricPOD`` with ``regressor="gpr"``,
    ``sklearn.gaussian_process``, ...) or with a bare ``(X) -> (mean, std)`` callable.

``"laplace"`` (:class:`~pinneapple_analysis.uncertainty.laplace.LaplaceHead`)
    A post-hoc Laplace posterior over the trained weights -- last-layer by default, diagonal Fisher with
    ``scope="all"`` -- through :class:`~pinneapple_analysis.uncertainty.laplace.LaplaceUQ`. No retraining and no
    extra models: one pass over the calibration split. Pass ``output_scale=`` the ansatz's distance function when
    the model carries a **hard** constraint, so the width shrinks where the constraint pins the output.

``"residual"`` (:class:`~pinneapple_analysis.uncertainty.physics_residual.ResidualScaleHead`)
    The model's own PDE residual as the local scale, calibrated conformally
    (:class:`~pinneapple_analysis.uncertainty.physics_residual.ResidualScaleHead`). Takes ``residual_fn=``, a
    callable ``X -> residual``; the only method here that is *local* without being built from weight spread.

None of these is calibrated by construction: an ensemble spread is epistemic, dropout spread is neither aleatoric
nor epistemic in a precise sense, and a GP's posterior is only as good as its kernel. Measuring the coverage on
unseen data (``pinneapple_lab.uq.coverage_check``, ``pinneapple_analysis.uncertainty.calibration``) is what turns a
width into an interval you may quote, and :mod:`pinneapple_analysis.uncertainty.recalibration` fixes the width when
it misses.

    from pinneapple_analysis.uncertainty.heads import mean_std
    mean, std = mean_std(model, X_test, method="mc_dropout", n_samples=200)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.conformal import conformal_quantile, conformal_quantile_valid

__all__ = [
    "MeanStdHead",
    "EnsembleHead",
    "MCDropoutHead",
    "ConformalHead",
    "GPHead",
    "build_head",
    "mean_std",
    "METHODS",
]

METHODS = {"ensemble": "EnsembleHead", "mc_dropout": "MCDropoutHead", "conformal": "ConformalHead",
           "conformal_groups": "GroupConformalHead", "gp": "GPHead", "laplace": "LaplaceHead",
           "residual": "ResidualScaleHead"}


def _z(level: float) -> float:
    """Two-sided z of the central ``level`` interval."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1); got {level}")
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))


def _np(a: Any) -> np.ndarray:
    """Float64 NumPy copy of a tensor, array or ``ModelOutput``-like object (which carries the field in ``.y``)."""
    if hasattr(a, "y") and not isinstance(a, (np.ndarray, list, tuple)):
        a = a.y
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=float)


def _as_input(X: Any) -> np.ndarray:
    """The inputs as a 2-D ``(cases, features)`` float64 array: a 1-D array is a batch of one-feature cases (the
    layout every tabular model and every NumPy callable here expects), a tensor or a ``ModelOutput`` is converted."""
    a = _np(X)
    return a.reshape(-1, 1) if a.ndim == 1 else a


class MeanStdHead:
    """The contract: a name, a nominal ``level``, ``mean_std(X)`` and ``intervals(X)``."""
    name = "head"
    level: float = 0.9

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - contract
        raise NotImplementedError

    def intervals(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mean, lower, upper)`` of the central ``level`` interval of :meth:`mean_std`."""
        mean, std = self.mean_std(X)
        z = _z(self.level)
        return mean, mean - z * std, mean + z * std

    def coverage(self, X: Any, y: Any) -> float:
        """Fraction of ``y`` inside the central ``level`` interval at ``X`` (measure it on data the head never saw)."""
        _, lower, upper = self.intervals(X)
        t = _np(y)
        return float(np.mean((t >= lower) & (t <= upper)))

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(name={self.name!r}, level={self.level:g})"


@dataclass
class EnsembleHead(MeanStdHead):
    """Deep ensemble: mean and sample standard deviation (``ddof=1``) across the members.

    ``members`` are callables ``X -> (n, ...)`` (NumPy or a torch ``nn.Module``); with fewer than two members there
    is no spread to measure and the head refuses instead of returning a NaN width.
    """
    members: list[Any]
    level: float = 0.9
    name: str = "deep ensemble"

    def __post_init__(self) -> None:
        if len(self.members) < 2:
            raise ValueError(f"an ensemble head needs at least two members; got {len(self.members)}")

    def _one(self, member: Any, X: np.ndarray) -> np.ndarray:
        import torch
        if isinstance(member, torch.nn.Module):
            member.eval()
            dtype = next((p.dtype for p in member.parameters()), torch.float32)
            with torch.no_grad():
                return _np(member(torch.as_tensor(X, dtype=dtype)))
        return _np(member(X))

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        Xa = _as_input(X)
        P = np.stack([self._one(m, Xa) for m in self.members])
        return P.mean(axis=0), P.std(axis=0, ddof=1)


@dataclass
class MCDropoutHead(MeanStdHead):
    """Monte Carlo dropout: ``n_samples`` stochastic forward passes of the same model.

    The wrapper adds dropout to the hidden activations of every ``nn.Linear`` but the first (Gal & Ghahramani
    2016); the wrapped model's parameters and its BatchNorm buffers are left untouched.
    """
    model: Any
    n_samples: int = 100
    dropout_p: float = 0.1
    level: float = 0.9
    seed: int | None = None
    name: str = "mc dropout"
    _wrapper: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.n_samples < 2:
            raise ValueError(f"n_samples must be >= 2 to estimate a width; got {self.n_samples}")
        from pinneapple_analysis.uncertainty.mc_dropout import MCDropoutConfig, MCDropoutWrapper
        self._wrapper = MCDropoutWrapper(self.model, MCDropoutConfig(n_samples=self.n_samples,
                                                                    dropout_p=self.dropout_p, seed=self.seed))

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        import torch
        Xa = _as_input(X)
        dtype = next((p.dtype for p in self.model.parameters()), torch.float32) \
            if isinstance(self.model, torch.nn.Module) else torch.float32
        res = self._wrapper.predict_with_uncertainty(torch.as_tensor(Xa, dtype=dtype),
                                                    n_samples=self.n_samples, device=torch.device("cpu"))
        return _np(res.mean), _np(res.std)


@dataclass
class ConformalHead(MeanStdHead):
    """Split conformal prediction: a finite-sample half-width from a calibration set, no Gaussian assumption.

    ``calibrate(X_cal, y_cal)`` stores the ``ceil((n + 1)(1 - alpha))``-th smallest absolute residual (per sample,
    the largest over the output dimensions) -- :func:`conformal_quantile` -- which covers a new exchangeable
    sample with probability at least ``level`` whenever ``n`` is large enough
    (:func:`conformal_quantile_valid`). ``std`` is the *effective* Gaussian width ``q / z``: it reproduces the
    conformal interval through ``mean +- z std`` so the head plugs into the same ``predict()`` contract, while
    :meth:`intervals` returns the conformal interval unchanged.
    """
    model: Any
    level: float = 0.9
    name: str = "split conformal"
    quantile_: float | None = None
    n_cal: int = 0
    guarantee: bool = False

    @property
    def alpha(self) -> float:
        return 1.0 - self.level

    def _predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            dtype = next((p.dtype for p in self.model.parameters()), torch.float32)
            with torch.no_grad():
                return _np(self.model(torch.as_tensor(X, dtype=dtype)))
        return _np(self.model(X))

    def calibrate(self, X_cal: Any, y_cal: Any) -> ConformalHead:
        Xa, ya = _as_input(X_cal), _np(y_cal)
        n = len(Xa)
        if ya.ndim == 1:
            ya = ya.reshape(-1, 1)
        if ya.shape[0] != n:
            raise ValueError(f"{n} calibration inputs for {ya.shape[0]} targets")
        if ya.ndim > 2:                        # a field target: one score per case, over its flattened elements
            ya = ya.reshape(n, -1)
        r = np.abs(ya - self._predict(Xa).reshape(n, -1)).reshape(n, -1)
        scores = r.max(axis=1) if r.shape[1] > 1 else r.reshape(-1)
        self.quantile_ = conformal_quantile(scores, self.alpha)
        self.n_cal = int(n)
        self.guarantee = conformal_quantile_valid(self.n_cal, self.alpha)
        return self

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        if self.quantile_ is None:
            raise RuntimeError("calibrate(X_cal, y_cal) the conformal head before using it")
        mean = self._predict(_as_input(X))
        std = np.full_like(mean, self.quantile_ / _z(self.level))
        return mean, std

    def intervals(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.quantile_ is None:
            raise RuntimeError("calibrate(X_cal, y_cal) the conformal head before using it")
        mean = self._predict(_as_input(X))
        return mean, mean - self.quantile_, mean + self.quantile_


@dataclass
class GPHead(MeanStdHead):
    """A Gaussian process's own predictive standard deviation.

    ``gp`` is any object with ``predict(X, return_std=True) -> (mean, std)`` (``ParametricPOD`` with
    ``regressor="gpr"``, an ``sklearn`` ``GaussianProcessRegressor``, ...) or a callable returning that pair. A GP
    whose regressor reports no width (``ParametricPOD`` with ``rbf`` / ``nearest``) is refused: a missing standard
    deviation must not be turned into a zero one.
    """
    gp: Any
    level: float = 0.9
    name: str = "Gaussian process"
    noise_floor: float = 0.0

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        Xa = _as_input(X)
        out = self.gp.predict(Xa, return_std=True) if hasattr(self.gp, "predict") else self.gp(Xa)
        if not isinstance(out, tuple) or len(out) != 2 or out[1] is None:
            raise ValueError("this Gaussian process reports no predictive standard deviation (return_std=True "
                             "returned None); use a GP regressor or give a (X) -> (mean, std) callable")
        mean, std = _np(out[0]), _np(out[1])
        if self.noise_floor:
            std = np.sqrt(std ** 2 + float(self.noise_floor) ** 2)
        return mean, np.maximum(std, 0.0)


def _predictor(model: Any) -> Any:
    """``X -> NumPy`` for a torch module (``eval()``, no grad) or for a callable already at the NumPy level.

    The residual head and the conformal head both call the model with a NumPy array, which an ``nn.Module`` does not
    accept; wrapping here keeps the two heads usable with the same object the other heads take.
    """
    import torch
    if not isinstance(model, torch.nn.Module):
        return model

    def predict(X: Any) -> np.ndarray:
        model.eval()
        dtype = next((p.dtype for p in model.parameters()), torch.float32)
        with torch.no_grad():
            return _np(model(torch.as_tensor(np.asarray(X, dtype=float), dtype=dtype)))

    return predict


def _laplace_head(model: Any, *, X_cal: Any = None, y_cal: Any = None, level: float = 0.9,
                  output_scale: Any = None, config: Any = None, **kwargs: Any) -> MeanStdHead:
    """``LaplaceHead`` fitted on ``(X_cal, y_cal)``; ``kwargs`` go to ``LaplaceConfig`` (``scope=``,
    ``prior_precision=``, ``noise_variance=``, ``max_fit_points=``)."""
    from pinneapple_analysis.uncertainty.laplace import LaplaceConfig, LaplaceHead, LaplaceUQ
    if X_cal is None or y_cal is None:
        raise ValueError("method='laplace' needs X_cal= and y_cal= (the split the posterior is fitted on)")
    cfg = config if config is not None else LaplaceConfig(**kwargs)
    return LaplaceHead(uq=LaplaceUQ(model, cfg, output_scale=output_scale).fit(X_cal, y_cal), level=level)


def _residual_head(model: Any, *, residual_fn: Any = None, X_cal: Any = None, y_cal: Any = None,
                   alpha: float | None = None, level: float | None = None, floor_ratio: float = 1e-2,
                   violation_fn: Any = None, ansatz_scale: Any = None, **kwargs: Any) -> MeanStdHead:
    """``ResidualScaleHead`` over the point predictor ``model``, calibrated on ``(X_cal, y_cal)``.

    The head's own level is ``1 - alpha``, so ``level=`` (the argument every other head takes) is accepted and
    turned into ``alpha``; giving both and having them disagree is an error rather than a silent preference.
    ``violation_fn=`` (``X -> |u - g|``) and ``ansatz_scale=`` (``X -> a(x)``, the distance function of a hard ansatz)
    are what make the scale aware of the constraint.
    """
    from pinneapple_analysis.uncertainty.physics_residual import (
        ResidualScaleConfig,
        ResidualScaleHead,
    )
    if residual_fn is None:
        raise ValueError("method='residual' needs residual_fn= (X -> the PDE residual at each point)")
    if X_cal is None or y_cal is None:
        raise ValueError("method='residual' needs X_cal= and y_cal= (the split the scale is calibrated on)")
    if level is not None:
        if alpha is not None and abs((1.0 - float(level)) - float(alpha)) > 1e-12:
            raise ValueError(f"level={level} and alpha={alpha} disagree: the head's level is 1 - alpha")
        alpha = 1.0 - float(level)
    cfg = ResidualScaleConfig(alpha=0.1 if alpha is None else float(alpha), floor_ratio=floor_ratio, **kwargs)
    return ResidualScaleHead(predict=_predictor(model), residual_fn=residual_fn, config=cfg,
                             violation_fn=violation_fn, ansatz_scale=ansatz_scale).fit(X_cal, y_cal)


def _group_conformal_head(model: Any, *, group_fn: Any = None, X_cal: Any = None, y_cal: Any = None,
                          level: float = 0.9, min_group: int = 10, **kwargs: Any) -> MeanStdHead:
    """``GroupConformalHead`` calibrated on ``(X_cal, y_cal)``; ``group_fn`` maps a batch to one label per row."""
    from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead
    if group_fn is None:
        raise ValueError("method='conformal_groups' needs group_fn= (X -> one group label per row)")
    if X_cal is None or y_cal is None:
        raise ValueError("method='conformal_groups' needs X_cal= and y_cal= (a split per group to calibrate on)")
    return GroupConformalHead(model=model, group_fn=group_fn, level=level, min_group=min_group,
                              **kwargs).calibrate(X_cal, y_cal)


def build_head(method: str, **kwargs: Any) -> MeanStdHead:
    """Build the head of ``method`` (``"ensemble"``, ``"mc_dropout"``, ``"conformal"``, ``"gp"``, ``"laplace"``,
    ``"residual"``) with ``kwargs`` (``members=``, ``model=``, ``gp=``, ``n_samples=``, ``level=``, ``X_cal=``,
    ``y_cal=``, ``residual_fn=`` ...)."""
    if method == "ensemble":
        return EnsembleHead(**kwargs)
    if method == "mc_dropout":
        return MCDropoutHead(**kwargs)
    if method == "conformal":
        return ConformalHead(**kwargs)
    if method == "conformal_groups":
        return _group_conformal_head(**kwargs)
    if method == "gp":
        return GPHead(**kwargs)
    if method == "laplace":
        return _laplace_head(**kwargs)
    if method == "residual":
        return _residual_head(**kwargs)
    raise ValueError(f"unknown uncertainty method {method!r}; use one of {sorted(METHODS)}")


def mean_std(model: Any, X: Any, method: str = "mc_dropout", **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, std)`` of ``model`` at ``X`` by ``method``; one call, the same shape whatever the method is.

    ``method="ensemble"`` takes ``members=[...]``; ``"conformal"`` takes ``X_cal=`` and ``y_cal=`` (it calibrates
    first); ``"gp"`` takes ``gp=`` or expects ``model`` itself to be the GP; ``"mc_dropout"`` takes ``n_samples=``
    and ``dropout_p=``; ``"laplace"`` takes ``X_cal=``, ``y_cal=`` and optionally ``scope=`` / ``output_scale=``;
    ``"residual"`` takes ``residual_fn=``, ``X_cal=`` and ``y_cal=``.
    """
    if method == "ensemble":
        members = kwargs.pop("members", None)
        if members is None and isinstance(model, (list, tuple)):
            members = list(model)
        if members is None:
            raise ValueError("method='ensemble' needs members=[...] (or pass the list of members as `model`)")
        h: MeanStdHead = EnsembleHead(members=list(members), **kwargs)
    elif method == "conformal":
        X_cal, y_cal = kwargs.pop("X_cal", None), kwargs.pop("y_cal", None)
        if X_cal is None or y_cal is None:
            raise ValueError("method='conformal' needs X_cal= and y_cal= (data the model was not trained on)")
        h = ConformalHead(model=model, **kwargs).calibrate(X_cal, y_cal)
    elif method == "gp":
        h = GPHead(gp=kwargs.pop("gp", model), **kwargs)
    elif method == "mc_dropout":
        h = MCDropoutHead(model=model, **kwargs)
    elif method in ("laplace", "residual", "conformal_groups"):
        h = build_head(method, model=model, **kwargs)
    else:
        raise ValueError(f"unknown uncertainty method {method!r}; use one of {sorted(METHODS)}")
    return h.mean_std(X)
