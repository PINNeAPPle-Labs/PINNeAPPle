"""One uncertainty framework for every learned model: estimate, calibrate, gate, propagate, and the verdict.

The pieces of :mod:`pinneapple_analysis.uncertainty` answer one question each -- an ensemble gives a spread, a
conformal quantile gives an interval, an applicability domain gives a domain, a recalibration fixes a width that
misses its level. A surrogate in service needs the five answers *together*, for the same prediction, from one
object, and it needs the verdict that follows from them to be a measured statement rather than an impression.

:class:`UQFramework` is that object. It does not implement an estimator: every method it offers already exists in
this package and is reached through its adapter in :mod:`pinneapple_analysis.uncertainty.heads`, plus
:class:`AleatoricMeanStdHead` here, which reads a model's own variance head as the same ``(mean, std)`` contract.
What the framework adds is the composition and the accounting:

- **one prediction contract** -- value, width, interval, domain flag -- for a PINN, a neural operator (fields keep
  their trailing axes, so ``(cases, points)`` scores like ``(cases,)``), a GP, a POD-GP, an ONNX graph or any NumPy
  callable;
- **calibration measured, not assumed** -- ECE, PIT statistics, Gaussian NLL, sharpness and the coverage at a curve
  of levels, on a split the caller holds out from the head's fitting;
- **the widths calibrated in two senses** -- :class:`~pinneapple_analysis.uncertainty.recalibration.VarianceScaling`
  / :class:`~pinneapple_analysis.uncertainty.recalibration.TemperatureScaling` fix a Gaussian width that misses its
  level, and split conformal gives the distribution-free finite-sample interval, its guarantee reported only when
  ``n`` supports it;
- **out-of-distribution detection** -- an :class:`~pinneapple_analysis.uncertainty.applicability.ApplicabilityDomain`
  fitted on the reference inputs, per-case ``inside`` / ``sparse`` / ``outside`` and, when the caller labels the
  evaluation cases, the measured recall and rank AUROC of that gate;
- **propagation with the surrogate's own error inside** -- the Monte Carlo of the inputs, plus the probability of
  meeting the limits once the calibrated half-width is subtracted from the margin at every propagated sample;
- **the cost, measured** -- every model evaluation is counted by a forward hook, never assumed from the method's
  name, so an ensemble's ``k`` passes and a conformal head's one are both on the record;
- **an approve / reject verdict** -- the coverage admitted by the exact one-sided binomial lower bound of
  :func:`~pinneapple_analysis.uncertainty.interval_admission.coverage_lower_bound`, plus the criteria the caller states
  (calibration error, interval width, share of cases outside the domain). The verdict and its reasons travel in
  :class:`UQAssessment`; :mod:`pinneapple_veriphysics.uncertainty_gate` turns them into checks, a scope of use and
  the status of a validation case.

What this framework does not claim
----------------------------------
The coverage bound is exact for *independent cases*, which is what a held-out split of designs gives; the elements
of one field are correlated, so the bound is computed on the case level (a case counts when every element of it is
inside) and the element-level coverage is reported beside it, never substituted for it. The by-level curve is the
empirical CDF of the standardised residual against each level's ``z``: exact for a Gaussian width, and for a
conformal head it describes the effective Gaussian width -- the distribution-free interval is the one at the
framework's own level. The conformal guarantee is marginal over exchangeable cases and says nothing about a region
the calibration data do not cover, which is what the domain gate and the per-status coverage are for. No width here
is a safety margin until the coverage of *this* model on *this* use has been measured and the verdict is ``accept``.

    from pinneapple_analysis.uncertainty.framework import UQFramework, UQAcceptance
    fw = UQFramework.fit(model=None, members=[m1, m2, m3], method="ensemble",
                         X_cal=X_val, y_cal=y_val, X_ref=X_train)
    out = fw.predict(X_new)                       # value, std, interval, in_domain
    report = fw.assess(X_test, y_test, acceptance=UQAcceptance(min_coverage=0.9, max_mean_width=0.5))
    report.verdict["approved"], report.verdict["reasons"]
    report.to_dict()                              # the record VeriPhysics reads
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata, spearmanr

from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain
from pinneapple_analysis.uncertainty.calibration import CalibrationMetrics
from pinneapple_analysis.uncertainty.heads import (
    METHODS as HEAD_METHODS,
)
from pinneapple_analysis.uncertainty.heads import (
    ConformalHead,
    EnsembleHead,
    GPHead,
    MCDropoutHead,
    MeanStdHead,
    _z,
    build_head,
)
from pinneapple_analysis.uncertainty.interval_admission import coverage_lower_bound
from pinneapple_analysis.uncertainty.recalibration import (
    TemperatureScaling,
    VarianceScaling,
    recalibrate,
)
from pinneapple_analysis.uncertainty.tolerance import propagate_space, wilson_interval

__all__ = [
    "METHODS",
    "AleatoricMeanStdHead",
    "UQAcceptance",
    "UQAssessment",
    "UQFramework",
    "UQPrediction",
    "assess_uncertainty",
]

#: Every method the framework can be fitted with: the adapters of
#: :mod:`pinneapple_analysis.uncertainty.heads` -- ensemble, MC dropout, conformal, Gaussian process, Laplace and
#: the physics-residual scale -- and ``"aleatoric"``, a model's own variance head.
METHODS = (*sorted(HEAD_METHODS), "aleatoric")


# ============================================================================================== measured cost
class _Counted:
    """A callable model whose every call is counted; used for models that are not ``torch.nn.Module``."""

    __slots__ = ("counter", "model")

    def __init__(self, model: Any, counter: _Counter) -> None:
        self.model, self.counter = model, counter

    def __call__(self, X: Any) -> Any:
        self.counter.n += 1
        return self.model(X)


class _CountedGP:
    """The same for a Gaussian process, whose interface is ``predict(X, return_std=True)`` rather than ``__call__``."""

    __slots__ = ("counter", "gp")

    def __init__(self, gp: Any, counter: _Counter) -> None:
        self.gp, self.counter = gp, counter

    def predict(self, X: Any, return_std: bool = False) -> Any:
        self.counter.n += 1
        return self.gp.predict(X, return_std=return_std)

    def __call__(self, X: Any) -> Any:
        self.counter.n += 1
        return self.gp(X)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.gp, name)


class _Counter:
    """Count the model evaluations a method spends, measured by a forward hook (never assumed from its name)."""

    def __init__(self) -> None:
        self.n = 0
        self._handles: list[Any] = []

    def watch(self, model: Any) -> Any:
        """``model`` with its forward calls counted: a hook for an ``nn.Module``, a proxy otherwise."""
        import torch
        if isinstance(model, torch.nn.Module):
            self._handles.append(model.register_forward_hook(self._hook))
            return model
        return _Counted(model, self)

    def watch_gp(self, gp: Any) -> Any:
        import torch
        if isinstance(gp, torch.nn.Module):
            return self.watch(gp)
        return _CountedGP(gp, self)

    def _hook(self, module: Any, args: Any, output: Any) -> None:
        self.n += 1

    def release(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> _Counter:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


class _CountingHead(MeanStdHead):
    """A head of unknown internals, counted by the predictions it was asked for.

    The built-in heads are counted at the model (one entry per forward pass, which is what makes an ensemble's
    ``k`` passes and MC dropout's ``n`` comparable); a custom head whose models this framework cannot reach is
    counted at the head instead, and the cost record says so (``unit``) rather than passing the number off as model
    calls.
    """

    __slots__ = ("counter", "head")

    def __init__(self, head: MeanStdHead, counter: _Counter) -> None:
        self.head, self.counter = head, counter
        self.level = getattr(head, "level", 0.9)
        self.name = f"{getattr(head, 'name', type(head).__name__)} (counted per head call)"

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        self.counter.n += 1
        return self.head.mean_std(X)


def _watched(head: MeanStdHead, counter: _Counter) -> tuple[MeanStdHead, str]:
    """``head`` with its evaluations counted, and the unit those counts are in (the head itself is left as it is)."""
    if isinstance(head, EnsembleHead):
        return replace(head, members=[counter.watch(m) for m in head.members]), "model calls"
    if isinstance(head, (MCDropoutHead, ConformalHead, AleatoricMeanStdHead)):
        return replace(head, model=counter.watch(head.model)), "model calls"
    if isinstance(head, GPHead):
        return replace(head, gp=counter.watch_gp(head.gp)), "model calls"
    return _CountingHead(head, counter), "head evaluations"


# ====================================================================================== the aleatoric adapter
def _np(a: Any) -> np.ndarray:
    """Float64 NumPy copy of a tensor, array or ``ModelOutput``-like object (which carries the field in ``.y``)."""
    if hasattr(a, "y") and not isinstance(a, (np.ndarray, list, tuple)):
        a = a.y
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=float)


@dataclass
class AleatoricMeanStdHead(MeanStdHead):
    """A model's own variance head, read as the ``(mean, std)`` contract.

    An adapter, not an estimator: the variance is the one the model learned (``AleatoricHead``'s heteroscedastic
    Gaussian NLL, or any module whose forward returns ``(mean, log_variance)``). ``log_space`` says whether the
    second output is a log-variance (the ``AleatoricHead`` convention) or a variance; the standard deviation is its
    square root, floored at ``noise_floor`` so that a zero variance is not read downstream as a certain prediction.
    A model that returns a :class:`~pinneapple_analysis.uncertainty.core.UQResult`
    (``AleatoricHead.predict_with_uncertainty``) is read from that object instead.

    This head carries the *aleatoric* width only. The aleatoric/epistemic split from stochastic passes is a
    different question and lives in :meth:`UQFramework.components`.
    """

    model: Any
    level: float = 0.9
    log_space: bool = True
    noise_floor: float = 0.0
    name: str = "aleatoric"

    def _eval(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        import torch
        Xa = _np(X)
        if isinstance(self.model, torch.nn.Module):
            dtype = next((p.dtype for p in self.model.parameters()), torch.float32)
            self.model.eval()
            with torch.no_grad():
                out = self.model(torch.as_tensor(Xa, dtype=dtype))
        else:
            out = self.model(Xa)
        if isinstance(out, (tuple, list)) and len(out) == 2:      # (mean, log_variance), the AleatoricHead shape
            mean, second = _np(out[0]), _np(out[1])
            var = np.exp(second) if self.log_space else second
        elif isinstance(out, (torch.Tensor, np.ndarray)) or hasattr(out, "y"):
            both = _np(out)                                       # one tensor whose last axis holds (mean, second)
            if both.shape[-1] != 2:
                raise ValueError(f"{self.name}: a single-output model must return two columns (mean and "
                                 f"{'log-variance' if self.log_space else 'variance'}); got shape {both.shape}")
            mean, second = both[..., 0:1], both[..., 1:2]
            var = np.exp(second) if self.log_space else second
        elif hasattr(out, "mean") and hasattr(out, "std"):        # a UQResult
            mean, var = _np(out.mean), _np(out.std) ** 2
        else:
            raise ValueError(f"{self.name}: the model must return (mean, log_variance), a two-column output or a "
                             f"UQResult; got {type(out).__name__}")
        if var.shape != mean.shape:
            raise ValueError(f"{self.name}: the mean and the variance have different shapes "
                             f"({mean.shape} against {var.shape})")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(var)):
            raise ValueError(f"{self.name}: the model returned a non-finite mean or variance")
        std = np.sqrt(np.maximum(var, 0.0))
        if self.noise_floor:
            std = np.sqrt(std ** 2 + float(self.noise_floor) ** 2)
        return mean, std

    def mean_std(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        return self._eval(X)


# ================================================================================================ prediction
@dataclass(frozen=True)
class UQPrediction:
    """Value, width, interval and domain flag of one batch, from one method at one level.

    ``value``, ``std``, ``lower`` and ``upper`` keep the model's output shape after the leading case axis (a field
    surrogate returns ``(cases, points)``). ``in_domain`` / ``status`` / ``distance`` are per case and are ``None``
    when the framework carries no applicability domain. ``note`` carries a measured statement the caller must read
    together with the width -- the reason a width came out exactly zero, for instance -- and is ``None`` when there
    is nothing to say.
    """

    value: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    level: float
    method: str
    in_domain: np.ndarray | None = None
    status: np.ndarray | None = None
    distance: np.ndarray | None = None
    note: str | None = None

    @property
    def n_cases(self) -> int:
        return int(self.value.shape[0])

    @property
    def half_width(self) -> np.ndarray:
        """``(upper - lower) / 2``, the calibrated (or Gaussian) half-width at every element."""
        return 0.5 * (self.upper - self.lower)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"method": self.method, "level": self.level, "n_cases": self.n_cases,
                               "mean_half_width": float(np.mean(self.half_width))}
        if self.note:
            out["note"] = self.note
        if self.status is not None:
            out["status_counts"] = {s: int(np.sum(self.status == s)) for s in ("inside", "sparse", "outside")}
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return (f"UQPrediction(method={self.method!r}, level={self.level:g}, cases={self.n_cases}, "
                f"mean_half_width={float(np.mean(self.half_width)):.4g})")


# ================================================================================================ acceptance
@dataclass(frozen=True)
class UQAcceptance:
    """The criteria a verdict is decided against -- stated by the caller, never defaulted into a claim.

    ``min_coverage`` is compared with the *lower confidence bound* of the measured coverage (exact one-sided
    binomial at ``confidence``), not with the point estimate: a 0.9 interval that covered 0.9 of 200 cases is not
    evidence of 0.9 coverage. When it is ``None`` the nominal level of the interval is required. ``max_ece`` and
    ``max_outside_fraction`` are unset by default because the right value depends on the use: the framework reports
    the measured number either way and gates on it only when the caller names the threshold.
    """

    min_coverage: float | None = None
    max_mean_width: float | None = None
    min_samples: int = 200
    max_ece: float | None = None
    max_outside_fraction: float | None = None
    confidence: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return {"min_coverage": self.min_coverage,
                "max_mean_width": None if self.max_mean_width is None else float(self.max_mean_width),
                "min_samples": int(self.min_samples), "max_ece": self.max_ece,
                "max_outside_fraction": self.max_outside_fraction, "confidence": float(self.confidence)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> UQAcceptance:
        return cls(d.get("min_coverage"), d.get("max_mean_width"), int(d.get("min_samples", 200)),
                   d.get("max_ece"), d.get("max_outside_fraction"), float(d.get("confidence", 0.95)))


# ================================================================================================ assessment
@dataclass(frozen=True)
class UQAssessment:
    """What one evaluation of a fitted framework measured, and the verdict those measurements support.

    ``coverage`` is at the framework's level and ``by_level`` the same measurement over a curve of levels (the
    reliability of the interval, not only of one point on it). ``calibration`` carries the ECE, the PIT statistics
    and the Gaussian NLL; ``reliability`` how well the width tracks the error; ``ood`` the domain gate; ``cost`` the
    model evaluations and the wall time this assessment spent; ``verdict`` the approve / reject decision with its
    reasons and the criteria it was decided against.
    """

    method: str
    level: float
    n_cases: int
    n_elements: int
    coverage: dict[str, Any]
    by_level: list[dict[str, Any]]
    calibration: dict[str, Any]
    reliability: dict[str, Any]
    ood: dict[str, Any] | None
    cost: dict[str, Any]
    verdict: dict[str, Any]

    @property
    def approved(self) -> bool:
        return bool(self.verdict["approved"])

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "level": self.level, "n_cases": self.n_cases,
                "n_elements": self.n_elements, "coverage": self.coverage, "by_level": self.by_level,
                "calibration": self.calibration, "reliability": self.reliability, "ood": self.ood,
                "cost": self.cost, "verdict": self.verdict}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> UQAssessment:
        return cls(str(d["method"]), float(d["level"]), int(d["n_cases"]), int(d["n_elements"]),
                   dict(d["coverage"]), [dict(r) for r in d["by_level"]], dict(d["calibration"]),
                   dict(d["reliability"]), None if d.get("ood") is None else dict(d["ood"]), dict(d["cost"]),
                   dict(d["verdict"]))

    def render(self) -> str:
        """A few lines an engineer can read: what was measured, and the verdict with its reasons."""
        c, v = self.coverage, self.verdict
        lines = [f"Uncertainty assessment -- {self.method} at level {self.level:g} "
                 f"({self.n_cases} cases, {self.n_elements} elements)",
                 f"  coverage {c['empirical']:.3f} per element, {c['empirical_case']:.3f} per case, against "
                 f"{c['nominal']:.3f} nominal; lower bound {c['lower_bound']:.3f} at "
                 f"{v['criterion']['confidence']:.0%}; mean width {c['mean_width']:.4g}",
                 f"  calibration: ECE {self.calibration['ece']:.4f}, |z| mean "
                 f"{self.calibration['z_abs_mean']:.3f} (0.798 when Gaussian and calibrated), "
                 f"NLL {self.calibration['nll']:.4g}",
                 f"  cost: {self.cost['n_calls']} model calls over {self.cost['n_cases']} cases "
                 f"({self.cost['case_evaluations']} case evaluations), {self.cost['ms_per_case']:.3f} ms per case"]
        if self.ood is not None:
            lines.append(f"  domain: {self.ood['share_outside']:.1%} of the cases outside, "
                         f"{self.ood['share_sparse']:.1%} sparse"
                         + ("" if self.ood.get("auroc") is None
                            else f", gate AUROC {self.ood['auroc']:.3f}, recall {self.ood['recall']:.2f}"))
        lines.append(f"  verdict: {'ACCEPT' if v['approved'] else 'REJECT'}"
                     + ("" if not v["reasons"] else " -- " + "; ".join(v["reasons"])))
        return "\n".join(lines)


# ================================================================================================== framework
@dataclass
class UQFramework:
    """A fitted uncertainty method for one model: predict, measure, gate, propagate, and decide.

    Build it with :meth:`fit`, which also records the numbers of the calibration split; the head is the adapter of
    :mod:`pinneapple_analysis.uncertainty.heads` and the domain an
    :class:`~pinneapple_analysis.uncertainty.applicability.ApplicabilityDomain` fitted on the reference inputs. Every
    number the framework reports is measured at the call that reports it.
    """

    head: MeanStdHead
    method: str
    level: float = 0.9
    domain: ApplicabilityDomain | None = None
    recalibrator: VarianceScaling | TemperatureScaling | None = None
    fitted: dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, model: Any = None, *, method: str = "mc_dropout", X_cal: Any = None, y_cal: Any = None,
            X_ref: Any = None, level: float = 0.9, recalibrate_width: str | None = None,
            names: Sequence[str] | None = None, bounds: Mapping[str, tuple[float, float]] | None = None,
            k: int = 5, gate_level: float = 0.99, head: MeanStdHead | None = None,
            **head_kwargs: Any) -> UQFramework:
        """Fit the head of ``method`` on ``(X_cal, y_cal)`` and, when ``X_ref`` is given, the domain on it.

        ``method`` is one of :data:`METHODS`. ``model`` is the single model of ``"mc_dropout"``, ``"conformal"``,
        ``"gp"``, ``"laplace"``, ``"residual"`` and ``"aleatoric"``; ``"ensemble"`` takes ``members=[...]`` (or a
        list as ``model``). For ``"gp"`` the model is anything with ``predict(X, return_std=True)`` (or ``gp=`` may
        be given instead); for ``"laplace"`` and ``"residual"`` it is the trained network, and both are fitted on
        ``(X_cal, y_cal)`` -- no retraining and no extra models. ``X_ref`` fits
        the applicability domain; a field input ``(cases, points, channels)`` is flattened for it. The
        calibration split must be data the model was **not trained on**: it is what the conformal quantile and the
        recalibration are fitted to, and :meth:`assess` later measures on a third, independent split.

        ``X_cal`` / ``y_cal`` are only needed by the methods that fit on them (``"conformal"``, ``"conformal_groups"``,
        ``"laplace"``, ``"residual"``, and the recalibration): an ensemble or MC dropout needs no calibration data and
        is fitted with nothing but the model. ``head=`` is a head built elsewhere -- a model whose estimator this
        registry does not know, such as an external model's
        (:class:`~pinneapple_analysis.uncertainty.external.ExternalUQ`) -- and the framework composes it like any
        other; the head's own options are the head's, so ``head_kwargs`` must then be empty.

        ``recalibrate_width`` (``"variance"`` or ``"temperature"``) fits the one-parameter correction of
        :mod:`pinneapple_analysis.uncertainty.recalibration` on the calibration split; it is recorded in the fitted
        dictionary so that a reader knows the widths are no longer the model's own.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}; got {method!r}")
        if head is not None and head_kwargs:
            raise ValueError(f"head= was given, so {sorted(head_kwargs)} do not apply: they are the head's own "
                             f"options and the head was built with them")
        if head is None and method in ("conformal", "conformal_groups", "laplace", "residual") \
                and (X_cal is None or y_cal is None):
            raise ValueError(f"method={method!r} is fitted on a calibration split: pass X_cal= and y_cal= from data "
                             f"the model was not trained on")
        if head is not None:
            given_head = True                                        # built elsewhere: the registry is not consulted
        else:
            given_head = False
            head = _build_method_head(method, model, level, X_cal, y_cal, head_kwargs)

        fitted: dict[str, Any] = {"n_cal": None if y_cal is None else int(np.asarray(_np(y_cal)).shape[0]),
                                  "split": "calibration" if y_cal is not None else "none",
                                  "level": float(level), "method": method}
        if given_head:
            # the method name says what was asked for; this says what answered it
            fitted["head"] = {"name": str(getattr(head, "name", type(head).__name__)),
                              "type": type(head).__name__}
        recal: VarianceScaling | TemperatureScaling | None = None
        if recalibrate_width is not None:
            if recalibrate_width not in ("variance", "temperature"):
                raise ValueError("recalibrate_width must be 'variance', 'temperature' or None")
            mean, std = head.mean_std(X_cal)
            y_fit = _match_shape(_np(y_cal), np.asarray(mean).shape, "y_cal")
            fitted["calibration_before_recalibration"] = _calibration(mean, y_fit, _z(level) * std, level)
            recal = recalibrate(recalibrate_width, mean, y_fit, std, level=level)
            fitted["recalibration"] = recal.to_dict()
        if method == "conformal" and hasattr(head, "quantile_"):
            fitted["conformal"] = {"quantile": float(head.quantile_), "n_cal": int(head.n_cal),
                                   "guarantee": bool(head.guarantee),
                                   "exchangeability": "the calibration and the evaluation cases must be "
                                                      "exchangeable; a split by design or by geometry is what makes "
                                                      "that plausible, and a region they do not cover is unprotected"}
        elif method == "laplace" and hasattr(head, "uq"):
            # what the posterior was fitted to, and whether the ansatz's scale was folded into the Jacobian
            fitted["laplace"] = {**head.uq.fit_record.to_dict(),
                                 "output_scale": head.uq.output_scale is not None}
        elif method == "residual" and hasattr(head, "to_dict"):
            fitted["residual"] = head.to_dict()
        domain = None
        if X_ref is not None:
            ref = np.asarray(_np(X_ref), dtype=float)
            if ref.ndim > 2:                       # a field input: the domain lives on its flattened columns
                ref = ref.reshape(ref.shape[0], -1)
            domain = ApplicabilityDomain.fit(ref, names, bounds=bounds, k=k, level=gate_level)
        return cls(head=head, method=method, level=float(level), domain=domain, recalibrator=recal,
                   fitted=fitted)

    # -------------------------------------------------------------------------------------------- prediction
    def _prediction(self, head: MeanStdHead, X: Any, level: float | None = None) -> UQPrediction:
        """The prediction of ``head`` at ``level``, with the recalibration factor applied when one was fitted."""
        lv = self.level if level is None else float(level)
        mean, std = head.mean_std(X)
        std = np.asarray(std, dtype=float)
        if self.recalibrator is not None:
            std = self.recalibrator.scale(std)
        half = np.maximum(_z(lv) * std, 0.0)
        status = in_domain = distance = None
        if self.domain is not None:
            a = _np(X)
            if a.ndim > 2:                         # (cases, points, channels): the flattened columns of the domain
                a = a.reshape(a.shape[0], -1)
            if a.ndim == 2 and a.shape[1] == self.domain.dim:
                gate = self.domain.assess(a)
                status, distance = gate["status"], gate["knn_distance"]
                in_domain = gate["status"] != "outside"
        return UQPrediction(value=np.asarray(mean, dtype=float), std=std, lower=mean - half, upper=mean + half,
                            level=lv, method=self.method, in_domain=in_domain, status=status, distance=distance)

    def predict(self, X: Any, level: float | None = None) -> UQPrediction:
        """The value, the calibrated width, the interval and the domain flag of every case in ``X``.

        ``std`` is the standard deviation that reproduces the half-width at ``level`` (for a conformal head it is
        the effective Gaussian width ``q / z``, so ``value +- z std`` *is* the conformal interval).
        """
        return self._prediction(self.head, X, level)

    # --------------------------------------------------------------------------------------------- assessment
    def assess(self, X_test: Any, y_test: Any, *, acceptance: UQAcceptance | None = None,
               ood_labels: Sequence[bool] | None = None,
               levels: Sequence[float] = (0.5, 0.8, 0.9, 0.95, 0.99)) -> UQAssessment:
        """Measure coverage, calibration, the domain gate and the cost on a split the head never saw, and decide.

        ``y_test`` has the shape of the model's output (leading axis: the case). ``ood_labels`` marks the cases that
        are genuinely outside the reference domain (``True``), which is what turns the gate into a measured detector:
        its recall, false-positive rate and rank AUROC against those labels are reported, never assumed.
        """
        acc = acceptance or UQAcceptance()
        with _Counter() as counter:
            t0 = time.perf_counter()
            head, unit = _watched(self.head, counter)
            pred = self._prediction(head, X_test)
            seconds = time.perf_counter() - t0
        n_forward, n_cases = int(counter.n), int(pred.value.shape[0])
        p, lo, hi = pred.value, pred.lower, pred.upper
        y = _match_shape(_np(y_test), p.shape, "y_test")

        def flat(a: np.ndarray) -> np.ndarray:
            return a.reshape(n_cases, -1)

        Yf, Pf, LOf, HIf = flat(y), flat(p), flat(lo), flat(hi)
        inside = (Yf >= LOf) & (Yf <= HIf)                    # per case and element
        case_inside = np.all(inside, axis=1)                   # a case counts when every element is inside
        k_cases, k_el, n_el = int(case_inside.sum()), int(inside.sum()), int(inside.size)
        width = HIf - LOf

        min_cov = self.level if acc.min_coverage is None else float(acc.min_coverage)
        # the exact binomial bound on the case level, which is the level whose cases are independent (the elements
        # of one field are not, so an element-level bound would overstate what was measured)
        bound = coverage_lower_bound(k_cases, n_cases, acc.confidence)
        mean_width = float(np.mean(width))
        coverage = {"nominal": float(self.level), "empirical": k_el / n_el,
                    "empirical_case": k_cases / n_cases, "lower_bound": bound,
                    "wilson_ci": list(wilson_interval(k_cases, n_cases, acc.confidence)),
                    "n_cases": n_cases, "n_elements": n_el,
                    "mean_width": mean_width, "mean_half_width": float(np.mean(0.5 * width)),
                    "width_relative": float(np.mean(width) / max(np.mean(np.abs(Yf)), 1e-300)),
                    "criterion_min_coverage": min_cov}
        by_level = [_level_row(Pf, Yf, pred.std.reshape(n_cases, -1), lv, acc.confidence)
                    for lv in sorted({float(v) for v in levels})]
        calibration = _calibration(p, y, 0.5 * (hi - lo), self.level)
        reliability = _reliability(Yf, Pf, width)
        ood = _ood(pred, ood_labels=ood_labels, case_inside=case_inside)
        if ood is not None and self.domain is not None:
            dom = self.domain.to_dict()
            ood["verified_ranges"] = [{"name": n, "lower": lo, "upper": hi}
                                      for n, lo, hi in zip(dom["names"], dom["lo"], dom["hi"], strict=True)]
        cost = {"method": self.method, "n_cases": n_cases, "n_calls": n_forward, "unit": unit,
                "case_evaluations": n_forward * n_cases, "seconds": seconds,
                "ms_per_case": 1000.0 * seconds / max(n_cases, 1),
                "ms_per_call": 1000.0 * seconds / max(n_forward, 1)}

        reasons: list[str] = []
        if n_cases < acc.min_samples:
            reasons.append("insufficient independent evaluation cases")
        if bound < min_cov:
            reasons.append("coverage lower confidence bound below requirement")
        if acc.max_mean_width is not None and mean_width > float(acc.max_mean_width):
            reasons.append("interval width exceeds tolerance")
        if acc.max_ece is not None and calibration["ece"] > float(acc.max_ece):
            reasons.append(f"calibration error {calibration['ece']:.4f} above the accepted {float(acc.max_ece):.4f}")
        if acc.max_outside_fraction is not None and ood is not None \
                and ood["share_outside"] > float(acc.max_outside_fraction):
            reasons.append(f"{ood['share_outside']:.1%} of the cases are outside the reference domain, above the "
                           f"accepted {float(acc.max_outside_fraction):.1%}")
        verdict = {"approved": not reasons, "status": "accept" if not reasons else "reject",
                   "reasons": reasons, "criterion": acc.to_dict(),
                   "coverage_bound": bound, "min_coverage": min_cov,
                   "admission": "exact one-sided binomial lower bound on the case-level coverage"}
        return UQAssessment(method=self.method, level=self.level, n_cases=n_cases, n_elements=n_el,
                            coverage=coverage, by_level=by_level, calibration=calibration,
                            reliability=reliability, ood=ood, cost=cost, verdict=verdict)

    # ---------------------------------------------------------------------------------------------- decompose
    def components(self, X: Any, *, n_samples: int = 100) -> dict[str, np.ndarray | None]:
        """The aleatoric and epistemic parts of the width, when the model exposes both.

        Delegates to :func:`~pinneapple_analysis.uncertainty.decomposition.decompose_uncertainty` (stochastic passes
        of a model whose forward returns ``(mean, log_variance)``). A model without a variance head has no aleatoric
        part to separate, and this refuses rather than returning the total twice under two names.
        """
        import torch

        from pinneapple_analysis.uncertainty.decomposition import decompose_uncertainty

        model = self.head.members if isinstance(self.head, EnsembleHead) else getattr(self.head, "model", None)
        if model is None or isinstance(model, (list, tuple)):
            raise ValueError(f"a {self.method!r} head has no single model to decompose; use a heteroscedastic "
                             "model (method='aleatoric') with dropout for the aleatoric/epistemic split")
        res = decompose_uncertainty(model, torch.as_tensor(_np(X), dtype=torch.float32),
                                    n_samples=n_samples, has_aleatoric=True)
        return {"total": _np(res.std),
                "aleatoric": None if res.aleatoric_std is None else _np(res.aleatoric_std),
                "epistemic": None if res.epistemic_std is None else _np(res.epistemic_std)}

    # --------------------------------------------------------------------------------------------- propagate
    def propagate(self, fn: Callable[[np.ndarray], np.ndarray], space: Any, *, limits: Any = None,
                  n: int = 4096, method: str = "lhs", seed: int = 0, level: float | None = None) -> dict[str, Any]:
        """The inputs' Monte Carlo, with the surrogate's own calibrated width inside the margin.

        ``fn`` maps the uncertain inputs to the output; ``space`` is the list of
        :class:`~pinneapple_analysis.uncertainty.distributions.UncertainParameter` (or anything
        :func:`~pinneapple_analysis.uncertainty.distributions.as_space` accepts) and ``limits`` the acceptance limits
        -- ``(lo, hi)`` of scalars or of one entry per output, or ``{output_name: (lo, hi)}``. Besides the plain
        probability of meeting them
        (:func:`~pinneapple_analysis.uncertainty.tolerance.propagate_space`), this reports the probability once the
        calibrated half-width is subtracted from the margin **at every sample**, which is the question a decision
        actually asks, and the share of the propagated inputs that leave the reference domain.
        """
        lv = self.level if level is None else float(level)
        pairs = None if limits is None else _limit_arrays(limits)
        with _Counter() as counter:
            t0 = time.perf_counter()
            head, unit = _watched(self.head, counter)
            try:
                res = propagate_space(fn, space, n=n, method=method, limits=pairs, seed=seed)
            except ValueError as exc:
                raise ValueError(f"the propagation failed: {exc}. Limits must give one (lower, upper) pair per "
                                 f"output of fn, and fn must map (n, d) inputs to (n,) or (n, m) outputs.") from exc
            Y = np.asarray(res.outputs, dtype=float)
            half = np.asarray(self._prediction(head, res.inputs, lv).half_width, dtype=float)
            if half.shape != Y.shape:
                if half.size != Y.size:
                    raise ValueError(f"the model returns {half.size} widths for {Y.size} propagated outputs")
                half = half.reshape(Y.shape)
            seconds = time.perf_counter() - t0
        out: dict[str, Any] = {"n": int(res.n), "propagation_method": method, "level": lv,
                               "mean": np.asarray(res.mean).ravel().tolist(),
                               "std": np.asarray(res.std).ravel().tolist(),
                               "percentiles": {str(p): np.asarray(v).ravel().tolist()
                                               for p, v in res.percentiles.items()},
                               "half_width_mean": float(np.mean(half)),
                               "half_width_relative": float(np.mean(half) / max(np.mean(np.abs(Y)), 1e-300)),
                               "cost": {"n_calls": int(counter.n), "unit": unit, "seconds": seconds}}
        if self.domain is not None:
            Xa = np.asarray(res.inputs, dtype=float)
            if Xa.ndim > 2:
                Xa = Xa.reshape(Xa.shape[0], -1)
            if Xa.ndim == 2 and Xa.shape[1] == self.domain.dim:
                st = self.domain.assess(Xa)["status"]
                out["share_outside"] = float(np.mean(st == "outside"))
                out["share_sparse"] = float(np.mean(st == "sparse"))
        if pairs is not None:
            lo_l, hi_l = pairs
            sure = (Y - half >= lo_l) & (Y + half <= hi_l)
            k = int(np.all(sure, axis=1).sum()) if sure.ndim == 2 else int(sure.sum())
            n_s = int(sure.shape[0]) if sure.ndim == 2 else int(sure.size)
            out["p_within"] = res.p_within
            out["p_within_ci"] = None if res.p_within_ci is None else list(res.p_within_ci)
            out["p_within_with_model_error"] = k / max(n_s, 1)
            out["p_within_with_model_error_ci"] = list(wilson_interval(k, max(n_s, 1), lv))
        return out

    # ------------------------------------------------------------------------------------------------- record
    def to_dict(self) -> dict[str, Any]:
        """The record of the fitted method: what it is, what it was fitted on, its domain and its limits."""
        return {"schema": "pinneapple-uq-framework/v1", "method": self.method, "level": self.level,
                "fitted": dict(self.fitted),
                "recalibration": None if self.recalibrator is None else self.recalibrator.to_dict(),
                "domain": None if self.domain is None else self.domain.to_full_dict()}

    def save(self, path: str) -> str:
        """Write :meth:`to_dict` to ``path`` -- the record, not the weights, which the model loads by its own means."""
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1, default=str)
        return path

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, model: Any = None, members: Sequence[Any] | None = None,
                  **head_kwargs: Any) -> UQFramework:
        """Rebuild a framework from :meth:`to_dict`, with the model (or the members) it was fitted with."""
        method, level = str(d["method"]), float(d.get("level", 0.9))
        head: MeanStdHead
        if method == "ensemble":
            if not members:
                raise ValueError("method='ensemble' needs members=[...] to be rebuilt")
            head = EnsembleHead(members=list(members), level=level, **head_kwargs)
        elif method == "aleatoric":
            head = AleatoricMeanStdHead(model=model, level=level, **head_kwargs)
        elif method == "conformal":
            head = ConformalHead(model=model, level=level, **head_kwargs)
            q = (d.get("fitted") or {}).get("conformal") or {}
            if q:
                head.quantile_, head.n_cal = float(q["quantile"]), int(q["n_cal"])
                head.guarantee = bool(q.get("guarantee", False))
        else:
            head = build_head(method, model=model, level=level, **head_kwargs)
        rec = d.get("recalibration")
        recal = None
        if rec:
            recal = (VarianceScaling.from_dict(dict(rec)) if rec.get("kind") == "variance"
                     else TemperatureScaling.from_dict(dict(rec)))
        dom = d.get("domain")
        domain = None if not dom else ApplicabilityDomain.from_dict(dict(dom))
        return cls(head=head, method=method, level=level, domain=domain, recalibrator=recal,
                   fitted=dict(d.get("fitted") or {}))


# ==================================================================================================== helpers
def _build_method_head(method: str, model: Any, level: float, X_cal: Any, y_cal: Any,
                       head_kwargs: dict[str, Any]) -> MeanStdHead:
    """The head of ``method``, built from the registry of :mod:`pinneapple_analysis.uncertainty.heads`.

    ``head_kwargs`` is the caller's dict and is consumed here (``members=`` is popped); a method that fits on a
    calibration split gets ``X_cal`` / ``y_cal``, the ones that do not are built from the model alone.
    """
    if method == "aleatoric":
        return AleatoricMeanStdHead(model=model, level=level, **head_kwargs)
    if method == "ensemble":
        members = head_kwargs.pop("members", None)
        if members is None and isinstance(model, (list, tuple)):
            members = list(model)
        if members is None:
            raise ValueError("method='ensemble' needs members=[...] (or a list as `model`)")
        return EnsembleHead(members=list(members), level=level, **head_kwargs)
    if method == "conformal":
        return ConformalHead(model=model, level=level, **head_kwargs).calibrate(X_cal, y_cal)
    if method == "gp":
        return GPHead(gp=head_kwargs.pop("gp", model), level=level, **head_kwargs)
    if method in ("laplace", "residual", "conformal_groups"):
        # both are fitted on the calibration split, so it goes to the builder; "laplace" takes scope=,
        # prior_precision= and output_scale=, "residual" takes residual_fn= and alpha=
        return build_head(method, model=model, level=level, X_cal=X_cal, y_cal=y_cal, **head_kwargs)
    return build_head(method, model=model, level=level, **head_kwargs)


def _match_shape(a: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    """``a`` reshaped to ``shape`` when it holds the same number of values; a clear error when it does not."""
    a = np.asarray(a, dtype=float)
    if a.shape != shape:
        if a.size != int(np.prod(shape)):
            raise ValueError(f"{name} has {a.size} values for {int(np.prod(shape))} predictions; the shapes must "
                             f"match ({name} {a.shape}, prediction {shape})")
        a = a.reshape(shape)
    return a


def _limit_arrays(limits: Any) -> tuple[Any, Any]:
    """``(lo, hi)`` from a ``(lower, upper)`` pair of scalars or per-output arrays, or a ``{name: (lower, upper)}``
    mapping -- the two forms :func:`~pinneapple_analysis.uncertainty.tolerance.propagate_space` takes, spelled out."""
    if isinstance(limits, Mapping):
        pairs = [tuple(p) for p in limits.values()]
        return (np.array([-np.inf if p[0] is None else float(p[0]) for p in pairs], dtype=float),
                np.array([np.inf if p[1] is None else float(p[1]) for p in pairs], dtype=float))
    seq = list(limits)
    if len(seq) != 2 or any(isinstance(v, (tuple, list, dict)) for v in seq):
        raise ValueError(f"limits must be a (lower, upper) pair or a {{name: (lower, upper)}} mapping; got "
                         f"{limits!r}")
    return seq[0], seq[1]


def _level_row(Pf: np.ndarray, Yf: np.ndarray, std: np.ndarray, level: float,
               confidence: float) -> dict[str, Any]:
    """Coverage at one level from the standardised residual: ``|y - pred| <= z(level) * std``.

    No interval is recomputed and no model is evaluated again: the head's width is a ``z`` multiple of its own
    ``std``, so this row is that multiple at ``level`` (exact for a Gaussian width; for a conformal head it
    describes the effective Gaussian width, whose distribution-free interval is the one at the fitted level).
    """
    z = _z(level)
    hit = np.abs(Yf - Pf) <= z * std
    k, n = int(hit.sum()), int(hit.size)
    return {"level": float(level), "coverage": k / max(n, 1),
            "wilson_ci": list(wilson_interval(k, max(n, 1), confidence)), "n": n}


def _calibration(p: np.ndarray, y: np.ndarray, half: np.ndarray, level: float) -> dict[str, float]:
    """ECE, PIT statistics, Gaussian NLL and sharpness of one prediction against its targets.

    The metrics themselves come from :class:`~pinneapple_analysis.uncertainty.calibration.CalibrationMetrics`; the
    half-width at ``level`` is turned back into the standard deviation the Gaussian form needs (``half / z``).
    """
    import torch
    z = _z(level)
    std = np.maximum(np.asarray(half, dtype=float) / z, 1e-12)
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=float))  # noqa: E731 - one adapter, four calls
    tp, ty, ts = t(p), t(y), t(std)
    pit = np.asarray(norm.cdf((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) / std), dtype=float)
    return {"ece": float(CalibrationMetrics.expected_calibration_error(tp, ty, ts)),
            "coverage_at_level": float(CalibrationMetrics.coverage_at_level(tp, ty, ts, alpha=1.0 - level)),
            "sharpness": float(CalibrationMetrics.sharpness(ts)),
            "nll": float(CalibrationMetrics.nll_gaussian(tp, ty, ts)),
            "z_abs_mean": float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) / std)),
            "pit_mean": float(np.mean(pit)), "pit_std": float(np.std(pit))}


def _varies(a: np.ndarray) -> bool:
    """Whether ``a`` varies by more than floating-point noise of its own magnitude."""
    return a.size > 1 and float(np.std(a)) > 1e-12 * max(1.0, float(np.max(np.abs(a))))


def _reliability(Yf: np.ndarray, Pf: np.ndarray, width: np.ndarray) -> dict[str, Any]:
    """Whether the width tracks the error: the rank correlation of ``|y - pred|`` with the width, the error, and
    the width-to-error ratio (a narrow interval around a large error is not sharp, it is wrong)."""
    abs_err = np.abs(Yf - Pf)
    e, w = abs_err.ravel(), np.asarray(width, dtype=float).ravel()
    rho = None
    if _varies(e) and _varies(w):
        rho = float(spearmanr(e, w).statistic)
    return {"mae": float(np.mean(abs_err)), "rmse": float(np.sqrt(np.mean((Yf - Pf) ** 2))),
            "error_width_rank_correlation": rho,
            "mean_width": float(np.mean(w)),
            "width_to_error": float(np.mean(w) / max(np.mean(abs_err), 1e-300))}


def _ood(pred: UQPrediction, *, ood_labels: Sequence[bool] | None,
         case_inside: np.ndarray) -> dict[str, Any] | None:
    """The domain gate's own numbers, and its detection ability when the outside cases are labelled."""
    if pred.status is None:
        return None
    st = np.asarray(pred.status)
    out: dict[str, Any] = {
        "share_inside": float(np.mean(st == "inside")), "share_sparse": float(np.mean(st == "sparse")),
        "share_outside": float(np.mean(st == "outside")),
        "coverage_inside": float(np.mean(case_inside[st == "inside"])) if np.any(st == "inside") else None,
        "coverage_outside": float(np.mean(case_inside[st == "outside"])) if np.any(st == "outside") else None,
        "recall": None, "false_positive_rate": None, "auroc": None, "labelled": 0, "flagged": int(
            np.sum(st != "inside"))}
    if ood_labels is not None:
        labels = np.asarray(ood_labels, dtype=bool)
        if labels.shape != st.shape:
            raise ValueError(f"ood_labels has {labels.size} entries for {st.size} cases")
        flagged = st != "inside"
        tp, fp = int(np.sum(flagged & labels)), int(np.sum(flagged & ~labels))
        fn, tn = int(np.sum(~flagged & labels)), int(np.sum(~flagged & ~labels))
        out.update(labelled=int(labels.sum()), recall=tp / max(tp + fn, 1),
                   false_positive_rate=fp / max(fp + tn, 1),
                   auroc=None if pred.distance is None else _auroc(np.asarray(pred.distance, dtype=float),
                                                                   labels))
    return out


def _auroc(score: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank AUROC of ``score`` (higher = more out-of-distribution) against ``labels`` (True = outside).

    With one class present the number does not exist and this returns ``None`` rather than a made-up 0.5.
    """
    pos, neg = int(np.sum(labels)), int(np.sum(~labels))
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata(np.asarray(score, dtype=float))
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


# ============================================================================================ convenience
def assess_uncertainty(model: Any = None, X_cal: Any = None, y_cal: Any = None, X_test: Any = None,
                       y_test: Any = None, *, method: str = "mc_dropout", acceptance: UQAcceptance | None = None,
                       ood_labels: Sequence[bool] | None = None, **kwargs: Any) -> UQAssessment:
    """Fit and assess in one call: ``UQFramework.fit(...).assess(...)`` with the arguments passed through.

    ``kwargs`` go to :meth:`UQFramework.fit` (``members=``, ``X_ref=``, ``n_samples=``, ``recalibrate_width=``,
    ...), ``acceptance`` and ``ood_labels`` to :meth:`UQFramework.assess`.
    """
    fw = UQFramework.fit(model, method=method, X_cal=X_cal, y_cal=y_cal, **kwargs)
    return fw.assess(X_test, y_test, acceptance=acceptance, ood_labels=ood_labels)
