"""pinneapple_analysis — Model analysis, validation, and inversion.

Sub-modules
-----------
uncertainty     (was pinneapple_uq)
    Uncertainty quantification: aleatoric (AleatoricHead), epistemic
    (MCDropout, EnsembleUQ), conformal prediction, calibration, quantile
    regression, and the unified ``uq_predict`` entry point.

validation      (was pinneapple_validate)
    Physical consistency checks: conservation laws, boundary conditions,
    symmetry, comparison to analytical / solver reference solutions.

inverse_problems  (was pinneapple_inverse)
    Inverse problems: noise models (Gaussian, Huber, …), regularizers
    (Tikhonov, TV, L-curve), observation operators, sensitivity analysis
    (local / global Sobol), EKI / TEKI, and the high-level
    ``InverseProblemSolver``. Also includes SINDy equation discovery.

trust
    Pre-consumption trust scoring of a trained model's own predictions
    (OOD + residual + ensemble-variance), distinct from
    ``pinneapple_llm.guardrail.PhysicsGuardrail`` (verifies LLM-proposed
    specs) and ``pinneapple_systems.digital_twin``'s live sensor anomaly
    detection. See ``trust.TrustGate``.

decision
    Decision-level validation of a surrogate against the reference solver:
    the flip rate over design pairs, the rank preservation (Spearman,
    Kendall tau-b, top-k kept), the regret of the design it picks, the
    failure map over the design space, and the one-page
    ``decision_card`` that states a verdict. A field error says how wrong
    a model is; these say whether it changes the design.

posterior
    Bayesian inference on a small model: HMC (gradient, dual-averaged step
    size, adapted mass matrix) and an adaptive random walk, with the
    convergence diagnostics that decide whether the posterior can be quoted
    -- rank-normalised split R-hat, bulk effective sample size with Geyer's
    initial positive sequence, the Monte Carlo standard error of the mean,
    divergences, and the ``converged`` verdict they add up to. Imported
    explicitly as ``pinneapple_analysis.posterior``, so a run that never
    samples a posterior never pays for it.

Integration helpers
-------------------
``analyze_model(model, spec, x, ...)``
    Runs validation + UQ in one call; returns a combined result dict.
``invert(model, observations, ...)``
    High-level inverse-problem shortcut backed by InverseProblemSolver.

Usage
-----
>>> from pinneapple_analysis import validate_model, uq_predict, InverseProblemSolver
>>> report = validate_model(model, spec)
>>> uq = uq_predict(model, x_test, method="mc_dropout")
>>> solver = InverseProblemSolver(model, obs_op, misfit, regularizer, cfg)
"""
from __future__ import annotations

# ── sub-modules (new descriptive names) ───────────────────────────────────────
from . import decision, inverse_problems, trust, uncertainty, validation
from .decision import (
    DecisionCard,
    DecisionThresholds,
    FailureMap,
    FlipRate,
    RankPreservation,
    Regret,
    decision_card,
    failure_map,
    flip_rate,
    rank_preservation,
    regret,
)

# backward-compat aliases
uq       = uncertainty
validate = validation
inverse  = inverse_problems

# ── uncertainty re-exports ────────────────────────────────────────────────────
# ── adaptive fidelity (#161): surrogate or solver per request, with the reason recorded — the verdict, the
#    applicability domain, the interval width and, since #347, the trust horizon are its conditions
from .fidelity import FidelityPolicy, FidelityReport, audit, serve  # noqa: E402

# ── inverse_problems re-exports ───────────────────────────────────────────────
from .inverse_problems import (
    # Equation discovery
    CandidateLibrary,
    CauchyMisfit,
    ComposedObsOperator,
    CompositeRegularizer,
    # Noise models
    DataMisfitBase,
    # EKI
    EKIConfig,
    EKIHistory,
    EnsembleKalmanInversion,
    GaussianMisfit,
    GlobalSensitivity,
    HeteroscedasticMisfit,
    HuberMisfit,
    IdentifiabilityAnalyzer,
    IdentifiabilityResult,
    IntegralObsOperator,
    InverseProblemSolver,
    # High-level solver
    InverseSolverConfig,
    InverseSolverResult,
    IteratedEKI,
    LCurveResult,
    LCurveSelector,
    LinearObsOperator,
    # Sensitivity
    LocalSensitivity,
    LocalSensitivityResult,
    NeuralTermConfig,
    NeuralTermDiscovery,
    # Observation operators
    ObsOperatorBase,
    PointObsOperator,
    # Regularization
    RegularizerBase,
    ResidualAnalysisResult,
    ResidualAnalyzer,
    SINDyIdentifier,
    SINDyResult,
    SobolResult,
    SparsityRegularizer,
    StudentTMisfit,
    TikhonovRegularizer,
    TotalVariationRegularizer,
)

# ── two data levels in one workflow (#35): the co-kriging model, the equal-cost comparison and the router
from .multifidelity_workflow import (  # noqa: E402
    FidelityPlan,
    MultiFidelityRun,
    MultiFidelityWorkflow,
    benchmark_multifidelity_workflow,
    rod_fidelities,
)

# ── surrogate in the loop with a verification budget (#297): `pp.optimize.loop(space, surrogate, solver, budget=N)`
from .surrogate_loop import (  # noqa: E402
    Constraint,
    Design,
    EnsembleSurrogate,
    GaussianProcessSurrogate,
    LoopResult,
    Round,
    airfoil_reference,
    airfoil_solver,
    benchmark_loop,
    loop,
)

# ── trust re-exports ──────────────────────────────────────────────────────────
from .trust import TrustGate, TrustScore
from .uncertainty import (
    AleatoricHead,
    CalibrationMetrics,
    ConformalPredictor,
    EnsembleConfig,
    EnsembleUQ,
    MCDropout,
    MCDropoutConfig,
    MCDropoutWrapper,
    QuantileConfig,
    QuantileHead,
    QuantileLoss,
    UQResult,
    aleatoric_nll_loss,
    decompose_uncertainty,
    pinball_loss_torch,
    uq_predict,
)

# ── validation re-exports ─────────────────────────────────────────────────────
from .validation import (
    BoundaryCheck,
    CheckResult,
    ConservationCheck,
    PhysicsValidator,
    SymmetryCheck,
    ValidationReport,
    compare_to_analytical,
    validate_against_solver,
    validate_model,
)

# ── Integration helpers ────────────────────────────────────────────────────────

def analyze_model(model, spec, x_test, *, uq_method: str = "mc_dropout",
                  run_validate: bool = True, run_uq: bool = True) -> dict:
    """Run validation and uncertainty quantification in one call."""
    result: dict = {}
    if run_validate:
        from .validation import validate_model as _validate
        result["validation_report"] = _validate(model, spec)
    else:
        result["validation_report"] = None
    if run_uq:
        from .uncertainty import uq_predict as _uq
        result["uq_result"] = _uq(model, x_test, method=uq_method)
    else:
        result["uq_result"] = None
    return result


def invert(model, y_obs, sensor_locs, *,
           noise_std: float = 0.01,
           lambda_reg: float = 1e-3,
           method: str = "adam",
           n_iters: int = 2000) -> InverseSolverResult:
    """High-level inverse-problem shortcut (Gaussian misfit + Tikhonov)."""
    H = PointObsOperator(sensor_locs)
    D = GaussianMisfit(noise_std=noise_std)
    R = TikhonovRegularizer(lambda_reg=lambda_reg)
    cfg = InverseSolverConfig(method=method, n_iters=n_iters)
    solver = InverseProblemSolver(model, H, D, R, cfg)
    return solver.solve(y_obs, sensor_locs)


__all__ = [
    # Sub-modules (new names)
    "uncertainty", "validation", "inverse_problems", "trust", "decision", "fidelity",
    "serve", "audit", "FidelityPolicy", "FidelityReport",
    "multifidelity_workflow", "FidelityPlan", "MultiFidelityRun", "MultiFidelityWorkflow",
    "benchmark_multifidelity_workflow", "rod_fidelities",
    # surrogate in the loop with a verification budget (#297)
    "surrogate_loop", "loop", "Constraint", "Design", "Round", "LoopResult", "benchmark_loop",
    "airfoil_solver", "airfoil_reference", "GaussianProcessSurrogate", "EnsembleSurrogate",
    # Sub-modules (old aliases — backward compat)
    "uq", "validate", "inverse",
    # Integration
    "analyze_model", "invert",
    # uncertainty
    "UQResult", "uq_predict",
    "AleatoricHead", "aleatoric_nll_loss", "decompose_uncertainty",
    "MCDropout", "MCDropoutConfig", "MCDropoutWrapper",
    "EnsembleUQ", "EnsembleConfig",
    "ConformalPredictor", "CalibrationMetrics",
    "QuantileConfig", "QuantileHead", "QuantileLoss", "pinball_loss_torch",
    # validation
    "CheckResult", "ValidationReport",
    "ConservationCheck", "BoundaryCheck", "SymmetryCheck",
    "PhysicsValidator", "validate_model",
    "compare_to_analytical", "validate_against_solver",
    # inverse_problems
    "DataMisfitBase", "GaussianMisfit", "HuberMisfit",
    "CauchyMisfit", "StudentTMisfit", "HeteroscedasticMisfit",
    "RegularizerBase", "TikhonovRegularizer", "SparsityRegularizer",
    "TotalVariationRegularizer", "CompositeRegularizer", "LCurveSelector", "LCurveResult",
    "ObsOperatorBase", "PointObsOperator", "LinearObsOperator",
    "IntegralObsOperator", "ComposedObsOperator",
    "LocalSensitivity", "LocalSensitivityResult",
    "IdentifiabilityAnalyzer", "IdentifiabilityResult",
    "GlobalSensitivity", "SobolResult",
    "EKIConfig", "EKIHistory", "EnsembleKalmanInversion", "IteratedEKI",
    "InverseSolverConfig", "InverseSolverResult", "InverseProblemSolver",
    "CandidateLibrary", "SINDyResult", "SINDyIdentifier",
    "ResidualAnalysisResult", "ResidualAnalyzer",
    "NeuralTermConfig", "NeuralTermDiscovery",
    # trust
    "TrustGate", "TrustScore",
    # decision
    "FlipRate", "RankPreservation", "Regret", "FailureMap",
    "flip_rate", "rank_preservation", "regret", "failure_map",
    "DecisionThresholds", "DecisionCard", "decision_card",
]
