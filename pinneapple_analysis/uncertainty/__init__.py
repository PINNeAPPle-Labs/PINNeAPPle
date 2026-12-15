"""pinneapple_uq — Uncertainty Quantification for physics-informed neural networks.

This module provides a unified, PyTorch-native toolkit for estimating and
evaluating predictive uncertainty in PINNs and related surrogate models.

Uncertainty types
-----------------
``AleatoricHead`` / ``aleatoric_nll_loss``
    **Aleatoric (data) uncertainty** — irreducible noise in the data.
    The model learns both mean μ(x) and log-variance log σ²(x).
    Optimized via heteroscedastic Gaussian NLL.

``MCDropout`` / ``EnsembleUQ``
    **Epistemic (model) uncertainty** — reducible uncertainty from limited data
    or model capacity.  MC Dropout runs *n* stochastic forward passes;
    ensembles aggregate multiple independently-trained models.

``decompose_uncertainty``
    **Decomposition** — splits total variance into aleatoric + epistemic
    components from *n* stochastic passes of an AleatoricHead model.

``ConformalPredictor``
    **Conformal prediction** — distribution-free coverage guarantees via a
    held-out calibration set.

Quantile regression
-------------------
``QuantileHead`` / ``QuantileLoss``
    Learn conditional quantiles via pinball loss; also accessible from
    ``pinneapple_timeseries.uncertainty``.

Calibration utilities
---------------------
``CalibrationMetrics``
    Static methods for ECE, coverage, sharpness, and Gaussian NLL.

Resampling
----------
``block_bootstrap`` / ``group_bootstrap`` / ``skill_score`` / ``jackknife``
    Confidence intervals for autocorrelated or grouped errors (NumPy only).

Monitoring and tolerances
-------------------------
``assess_drift`` / ``DriftReport``
    Accuracy, interval coverage, per-feature KS input shift, out-of-range fraction and residual trend of a
    deployed surrogate, with an ok / review / retrain decision (NumPy + SciPy).
``propagate`` / ``ToleranceResult``
    Monte-Carlo propagation of input tolerances through any model, with the probability of meeting limits.
``propagate_space`` / ``polynomial_chaos``
    Propagation of inputs with any distribution (``distributions``: uniform, normal, truncated normal, lognormal,
    triangular) by Monte Carlo, Latin hypercube or Sobol sampling; least-squares polynomial chaos with its
    leave-one-out error and the Sobol indices it implies.

Studies on any model's predictions (NumPy)
------------------------------------------
``conformal_study``
    Split-conformal intervals calibrated on one split and their coverage measured on another (Wilson interval,
    per-group coverage, reliability across levels); absolute or normalised scores.
``ApplicabilityDomain`` / ``route_cases``
    Range and k-NN data-density gates on the inputs, and the rule that sends a case to the high-fidelity solver.
``uncertainty_study``
    All of the above for one model output: held-out coverage, gate, screened cases (with optional high-fidelity
    checks), propagation around an operating point.

Unified interface
-----------------
``uq_predict(model, x, method=...) -> UQResult``
    Single entry-point for all methods.  Supported *method* values:
    ``"mc_dropout"``, ``"ensemble"``, ``"aleatoric"``, ``"decompose"``.

Post-hoc posteriors and physics-based scales (no retraining, no extra models)
----------------------------------------------------------------------------
``LaplaceUQ`` / ``LaplaceConfig`` / ``select_prior_precision``
    A Laplace posterior over a trained network's weights: a dense last-layer inverse (the last-layer Bayesian
    inference of Snoek et al. 2015 and Kristiadi et al. 2020) or a diagonal Fisher over every weight. ``output_scale``
    folds a hard-constraint ansatz into the design, so the width vanishes exactly where the constraint is imposed
    (``laplace``).
``ResidualScaleHead`` / ``residual_magnitude``
    The PINN's own PDE residual as the local scale of its error, calibrated split-conformally, with the floor that
    keeps the scale finite where the residual vanishes (``physics_residual``).
``run_benchmark`` / ``BenchmarkConfig``
    The comparative benchmark behind those two: a manufactured problem, a soft and a hard constraint, seven
    estimators on one calibration and one test split, scored on cost, latency, coverage, calibration, PDE residual
    and boundary violation (``constrained_benchmark``, and ``docs/dev/UQ_RESTRICOES.md`` for the measured numbers).

``MeanStdHead`` / ``build_head`` / ``mean_std``
    One contract for the four estimates -- deep ensemble, MC dropout, split conformal, Gaussian process: ``(mean,
    std)`` and ``intervals(X)`` as NumPy arrays, whatever estimate is behind it (``heads``).
``VarianceScaling`` / ``TemperatureScaling`` / ``recalibrate``
    One-parameter recalibration of a width that misses its nominal coverage, fitted on a held-out set
    (``recalibration``).
``UQFramework`` / ``UQAssessment`` / ``UQAcceptance``
    The one object that composes all of the above for one model: fit a method on a calibration split, predict with
    the interval and the domain flag, measure coverage, calibration, cost and the domain gate on a held-out split,
    propagate the inputs with the model's own calibrated width inside the margin, and decide -- accept or reject
    against the criteria the caller states (``framework``). ``assess_uncertainty`` is fit-and-assess in one call.

``GuardedPredictor`` / ``Prediction``
    The one ``predict()`` contract: value, uncertainty and the in/out-of-domain flag from an applicability
    envelope, refusing or calling an attached solver for the cases outside it, with one audit record per fallback
    (``prediction``).

A model trained elsewhere
-------------------------
``ExternalModel`` / ``ExternalUQ`` / ``external_uq`` / ``OutputSpec`` / ``MissingIngredient``
    The same answers for a model this package did not train: any ``torch.nn.Module`` or plain callable, its output read
    as the caller declares it, behind the framework's own ``UQPrediction`` / ``UQAssessment``. Each method names the
    ingredient it is missing -- held-out residuals for conformal, a second model for an ensemble, dropout in train mode
    for MC dropout -- instead of returning a width that looks calibrated (``external``).

Quick start
-----------
>>> from pinneapple_analysis.uncertainty import uq_predict, AleatoricHead, decompose_uncertainty
>>> # Aleatoric-only
>>> head = AleatoricHead(base_model, out_dim=1, in_dim=2)
>>> result = uq_predict(head, x_test, method="aleatoric")
>>> print(result.aleatoric_std)
>>>
>>> # Full decomposition (aleatoric + epistemic via MC Dropout)
>>> from pinneapple_analysis.uncertainty import MCDropoutWrapper, MCDropoutConfig
>>> mcd = MCDropoutWrapper(head, MCDropoutConfig(n_samples=50))
>>> result = decompose_uncertainty(mcd, x_test)
>>> print(result.aleatoric_std, result.epistemic_std)
"""
from __future__ import annotations

from pinneapple_analysis.uncertainty.aleatoric import AleatoricHead, aleatoric_nll_loss
from pinneapple_analysis.uncertainty.applicability import (
    ApplicabilityDomain,
    route_cases,
    routing_summary,
)
from pinneapple_analysis.uncertainty.calibration import CalibrationMetrics
from pinneapple_analysis.uncertainty.conformal import ConformalPredictor
from pinneapple_analysis.uncertainty.conformal_groups import GroupConformalHead
from pinneapple_analysis.uncertainty.conformal_study import ConformalStudy, conformal_study
from pinneapple_analysis.uncertainty.constrained_benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkRow,
    ManufacturedCase,
    plot_benchmark,
    run_benchmark,
)
from pinneapple_analysis.uncertainty.core import UQResult, uq_predict
from pinneapple_analysis.uncertainty.decomposition import decompose_uncertainty
from pinneapple_analysis.uncertainty.distributions import UncertainParameter, as_space, sample_space
from pinneapple_analysis.uncertainty.drift import DriftReport, DriftThresholds, assess_drift
from pinneapple_analysis.uncertainty.ensemble import EnsembleConfig, EnsembleUQ
from pinneapple_analysis.uncertainty.external import (
    EXTERNAL_METHODS,
    ExternalModel,
    ExternalUQ,
    MissingIngredient,
    OutputSpec,
    external_uq,
)
from pinneapple_analysis.uncertainty.framework import (
    AleatoricMeanStdHead,
    UQAcceptance,
    UQAssessment,
    UQFramework,
    UQPrediction,
    assess_uncertainty,
)
from pinneapple_analysis.uncertainty.heads import (
    METHODS,
    ConformalHead,
    EnsembleHead,
    GPHead,
    MCDropoutHead,
    MeanStdHead,
    build_head,
    mean_std,
)
from pinneapple_analysis.uncertainty.laplace import (
    LaplaceConfig,
    LaplaceFit,
    LaplaceHead,
    LaplaceUQ,
    last_linear_layer,
    select_prior_precision,
)
from pinneapple_analysis.uncertainty.mc_dropout import MCDropout, MCDropoutConfig, MCDropoutWrapper
from pinneapple_analysis.uncertainty.pce import PCEResult, polynomial_chaos
from pinneapple_analysis.uncertainty.physics_residual import (
    ResidualScaleConfig,
    ResidualScaleHead,
    residual_magnitude,
    residual_scale_study,
    select_boundary_weight,
)
from pinneapple_analysis.uncertainty.prediction import (
    GuardedPredictor,
    OutsideEnvelope,
    Prediction,
    append_audit,
)
from pinneapple_analysis.uncertainty.quantile import (
    QuantileConfig,
    QuantileHead,
    QuantileLoss,
    crossing_rate,
    pinball_loss_torch,
)
from pinneapple_analysis.uncertainty.recalibration import (
    CALIBRATORS,
    TemperatureScaling,
    VarianceScaling,
    recalibrate,
    weighted_quantile,
)
from pinneapple_analysis.uncertainty.resampling import (
    block_bootstrap,
    group_bootstrap,
    jackknife,
    skill_score,
)
from pinneapple_analysis.uncertainty.residual_bound import (
    ResidualErrorCalibrator,
    coverage_study,
    darcy_problem,
    energy_error_bound,
)
from pinneapple_analysis.uncertainty.study import uncertainty_study
from pinneapple_analysis.uncertainty.tolerance import (
    ToleranceResult,
    propagate,
    propagate_space,
    wilson_interval,
)

from .calibration_report import (
    LEVELS,
    CalibrationReport,
    LevelReport,
    compare,
    report,
)
from .inventory import (
    INVENTORY,
    KINDS,
    MEANING,
    Estimate,
    Method,
    available,
    by_kind,
    combine,
    inventory,
    resolve,
    unavailable,
)

__all__ = [
    # Coverage and width reported together, for a calibrated model
    "CalibrationReport",
    "LevelReport",
    "LEVELS",
    "compare",
    "report",
    # The inventory: every method, what it measures, and whether it is reachable here
    "Estimate",
    "KINDS",
    "MEANING",
    "Method",
    "INVENTORY",
    "available",
    "by_kind",
    "combine",
    "inventory",
    "resolve",
    "unavailable",
    # Core types and unified interface
    "UQResult",
    "uq_predict",
    # Aleatoric (data) uncertainty
    "AleatoricHead",
    "aleatoric_nll_loss",
    # Uncertainty decomposition
    "decompose_uncertainty",
    # Monte Carlo Dropout (epistemic)
    "MCDropout",
    "MCDropoutConfig",
    "MCDropoutWrapper",
    # Ensemble UQ (epistemic)
    "EnsembleUQ",
    "EnsembleConfig",
    # Conformal prediction
    "ConformalPredictor",
    # Calibration
    "CalibrationMetrics",
    # Quantile regression
    "QuantileConfig",
    "QuantileHead",
    "crossing_rate",
    "QuantileLoss",
    "pinball_loss_torch",
    # Resampling confidence intervals (dependent data)
    "block_bootstrap",
    "group_bootstrap",
    "skill_score",
    "jackknife",
    # Surrogate monitoring and tolerance propagation
    "assess_drift",
    "DriftReport",
    "DriftThresholds",
    "propagate",
    "ToleranceResult",
    "wilson_interval",
    "ResidualErrorCalibrator",
    "coverage_study",
    "darcy_problem",
    "energy_error_bound",
    "propagate_space",
    "UncertainParameter",
    "as_space",
    "sample_space",
    "PCEResult",
    "polynomial_chaos",
    # One (mean, std) contract for every uncertainty method
    "MeanStdHead",
    "EnsembleHead",
    "MCDropoutHead",
    "ConformalHead",
    "GPHead",
    "build_head",
    "mean_std",
    "METHODS",
    # Recalibration of a width that misses its coverage
    "VarianceScaling",
    "TemperatureScaling",
    "recalibrate",
    "weighted_quantile",
    "CALIBRATORS",
    # One prediction contract: value, uncertainty, in/out of the envelope, audited fallback
    "Prediction",
    "GuardedPredictor",
    "OutsideEnvelope",
    "append_audit",
    # Studies on predictions: conformal coverage, applicability, routing
    "ConformalStudy",
    "conformal_study",
    "GroupConformalHead",
    "ApplicabilityDomain",
    "route_cases",
    "routing_summary",
    "uncertainty_study",
    # Laplace / last-layer Bayesian inference over a trained network (no retraining)
    "LaplaceConfig",
    "LaplaceFit",
    "LaplaceHead",
    "LaplaceUQ",
    "last_linear_layer",
    "select_prior_precision",
    # Uncertainty read off the physics residual, conformally calibrated
    "ResidualScaleConfig",
    "ResidualScaleHead",
    "residual_magnitude",
    "residual_scale_study",
    "select_boundary_weight",
    # The comparative benchmark of the estimators above, on a hard and a soft constraint
    "BenchmarkConfig",
    "BenchmarkResult",
    "BenchmarkRow",
    "ManufacturedCase",
    "run_benchmark",
    "plot_benchmark",
    # The one framework: fit, predict, measure, gate, propagate, decide
    "UQFramework",
    "UQAcceptance",
    "UQAssessment",
    "UQPrediction",
    "AleatoricMeanStdHead",
    "assess_uncertainty",
    # A model trained elsewhere: any torch.nn.Module or plain callable, with the same answers
    "ExternalModel",
    "ExternalUQ",
    "EXTERNAL_METHODS",
    "MissingIngredient",
    "OutputSpec",
    "external_uq",
]
