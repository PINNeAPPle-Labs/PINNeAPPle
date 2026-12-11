"""Conformal intervals region by region: the marginal guarantee, honoured inside each region separately.

Why this module exists
----------------------
Split conformal gives a *marginal* guarantee: over draws from the same distribution as the calibration data, the
interval covers ``1 - alpha`` of them. It says nothing about any subpopulation, and a single half-width is exactly as
wide as the worst region needs -- or, when the calibration split barely contains that region, as narrow as the
average allows. The second failure is the one that shows up in physics: measured on the benchmark of
:mod:`pinneapple_analysis.uncertainty.constrained_benchmark`, one constant-width interval covered 0.905 of a 2-D
field overall and **0.603** of its boundary, because the error there is three times the interior's.

Mondrian (group-conditional) conformal fixes that by calibrating one quantile per group instead of one for everyone
(Vovk et al. 2005; Angelopoulos & Bates 2022, sec. 4.1): within each group the exchangeability argument is unchanged,
so each group gets its own ``1 - alpha`` **provided the calibration split contains that group**. A group the
calibration never saw has no guarantee, and this head refuses to invent one -- it falls back to the pooled quantile
and says so in :attr:`GroupConformalHead.fell_back`.

The price is honest and measurable: the intervals are wider, group by group, than the single width, and the groups
are only as coarsely right as ``group_fn`` is. That is the trade this class exists to make explicit.

    from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead

    head = GroupConformalHead(model, group_fn=lambda X: (X[:, 0] > 0.9), level=0.9).calibrate(X_cal, y_cal)
    mean, lower, upper = head.intervals(X_test)
    head.coverage_by_group(X_test, y_test)      # what was actually achieved, per region

References
----------
Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer, ch. 4.

Angelopoulos, A. N. & Bates, S. (2022). *A Gentle Introduction to Conformal Prediction and Distribution-Free
Uncertainty Quantification*. arXiv:2107.07511, sec. 4.1 (Mondrian conformal prediction).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pinneapple_analysis.uncertainty.conformal import conformal_quantile
from pinneapple_analysis.uncertainty.heads import MeanStdHead, _as_input, _np, _z

__all__ = ["GroupConformalHead"]

#: A group with fewer calibration points than this falls back to the pooled quantile: a quantile read off three
#: points is not a quantile, it is one of the three, and calling it a guarantee would be worse than saying so.
MIN_GROUP = 10


@dataclass
class GroupConformalHead(MeanStdHead):
    """Split conformal with one quantile per group given by ``group_fn`` (Mondrian conformal prediction).

    ``group_fn`` maps a batch of inputs to one label per row (anything hashable: a bool for "on the boundary", a face
    id, a cluster). ``calibrate(X_cal, y_cal)`` stores a quantile per label; :meth:`intervals` looks the label up.
    A group with fewer than ``min_group`` calibration points, or one that never appeared, is served by the pooled
    quantile and recorded in :attr:`fell_back`, so a caller can see where the conditional guarantee does not reach.

    ``std`` is the effective Gaussian width ``q_group / z`` of that point's interval, the same convention as
    :class:`~pinneapple_analysis.uncertainty.heads.ConformalHead`.
    """

    model: Any
    group_fn: Callable[[Any], Any]
    level: float = 0.9
    name: str = "conformal by region"
    min_group: int = MIN_GROUP
    quantiles_: dict[str, float] = field(default_factory=dict)
    counts_: dict[str, int] = field(default_factory=dict)
    pooled_: float | None = None
    n_cal: int = 0
    fell_back: dict[str, str] = field(default_factory=dict)

    @property
    def alpha(self) -> float:
        return 1.0 - self.level

    # ------------------------------------------------------------------------------------- fitting
    def _predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
            dtype = next((p.dtype for p in self.model.parameters()), torch.float32)
            with torch.no_grad():
                return _np(self.model(torch.as_tensor(X, dtype=dtype))).reshape(-1)
        return _np(self.model(X)).reshape(-1)

    def _groups(self, X: np.ndarray) -> np.ndarray:
        g = np.asarray(self.group_fn(X), dtype=object).reshape(-1)
        if g.size != X.shape[0]:
            raise ValueError(f"group_fn returned {g.size} labels for {X.shape[0]} points")
        return np.array([str(v) for v in g])

    def calibrate(self, X_cal: Any, y_cal: Any) -> GroupConformalHead:
        """One quantile per group on the calibration split, plus the pooled one every group falls back to."""
        Xa = _as_input(X_cal)
        ya = _np(y_cal).reshape(-1)
        if ya.size != Xa.shape[0]:
            raise ValueError(f"{Xa.shape[0]} calibration inputs for {ya.size} targets")
        scores = np.abs(ya - self._predict(Xa))
        labels = self._groups(Xa)
        self.pooled_ = conformal_quantile(scores, self.alpha)
        self.quantiles_, self.counts_, self.fell_back = {}, {}, {}
        for label in np.unique(labels):
            group = scores[labels == label]
            self.counts_[str(label)] = int(group.size)
            if group.size < max(int(self.min_group), 1):
                self.fell_back[str(label)] = (f"{group.size} calibration points, fewer than min_group="
                                              f"{max(int(self.min_group), 1)}: the pooled quantile is used")
                continue
            self.quantiles_[str(label)] = conformal_quantile(group, self.alpha)
        self.n_cal = int(scores.size)
        for label, count in self.counts_.items():
            if label not in self.quantiles_:
                self.fell_back.setdefault(label, f"{count} calibration points")
        return self

    # ------------------------------------------------------------------------------------ predicting
    def _half(self, X: np.ndarray) -> np.ndarray:
        if self.pooled_ is None:
            raise RuntimeError("calibrate(X_cal, y_cal) the group conformal head before using it")
        labels = self._groups(X)
        out = np.full(labels.size, float(self.pooled_), dtype=np.float64)
        for i, label in enumerate(labels):
            if label in self.quantiles_:
                out[i] = self.quantiles_[label]
            elif label not in self.fell_back:
                self.fell_back[label] = "group not present in the calibration split: the pooled quantile is used"
        return out

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        Xa = _as_input(X)
        mean = self._predict(Xa)
        return mean, self._half(Xa) / _z(self.level)

    def intervals(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xa = _as_input(X)
        mean, half = self._predict(Xa), self._half(Xa)
        return mean, mean - half, mean + half

    def coverage_by_group(self, X: Any, y: Any) -> dict[str, dict[str, float]]:
        """Measured coverage and mean half-width per group on data the head never saw -- the claim's own audit."""
        Xa = _as_input(X)
        t = _np(y).reshape(-1)
        mean, low, high = self.intervals(Xa)
        labels = self._groups(Xa)
        covered = (t >= low) & (t <= high)
        out: dict[str, dict[str, float]] = {}
        for label in np.unique(labels):
            mask = labels == label
            out[str(label)] = {"n": float(mask.sum()), "coverage": float(covered[mask].mean()),
                               "mean_width": float(np.mean((high - low)[mask])),
                               "conditional": bool(str(label) in self.quantiles_)}
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.name, "level": self.level, "min_group": int(self.min_group),
                "n_cal": self.n_cal, "pooled_quantile": self.pooled_,
                "quantiles": dict(self.quantiles_), "groups": dict(self.counts_),
                "fell_back": dict(self.fell_back)}
