"""pinneapple_analysis.verification -- Physics verification building blocks.

Moved here from the PINNeAPPle-apps ``physics_verification_engine`` product
(``core/*.py``) so any code can import it; the HTTP service over these
modules is ``apps/verified_physics``.

Sub-modules
-----------
dimensional_analysis
    Real, first-principles dimensionless-number calculations (Reynolds,
    Prandtl, Peclet, Mach, Froude, Weber, Damkohler, a Nusselt
    correlation when its validity range is satisfied) plus a
    geometry-aware flow-regime classifier.

mesh_intelligence
    Mesh-quality assessment: per-triangle aspect ratio / equiangular
    skewness (real, computed from the mesh's own geometry), an
    explicitly-labeled y+-driven required-first-cell-height ESTIMATE,
    and a structured ``MeshQualityReport`` of what failed and why.

discrepancy_decomposition
    The four parts of a discrepancy, measured instead of assumed: numerical
    error (Richardson over three refinements plus Roache's GCI band), model
    error (the observation mean against the extrapolated value) and
    measurement noise (pure error between replicates), each with an
    interval, plus the two identities that make the split checkable --
    ``MSE = bias^2 + noise^2`` and ``bias = numerical + model_form``,
    point by point. See the module's docstring for what it refuses to
    separate.

causal_discrepancy
    Two independent tools: ``run_intervention``, a causal/intervention
    engine ("what happens if I change parameter X?") that retrains and
    re-verifies real runs and reports real percentage changes; and
    ``fit_discrepancy_model``, a Kennedy & O'Hagan (2001) model-form
    discrepancy correction (``y(x) = physics_model(x) + delta(x)``) fit
    by ordinary MSE regression on a held-out split.

knowledge_graph
    A real Physics Knowledge Graph (Phenomenon -> Equation ->
    Parameters -> Preset -> Reference -> VerificationMethod), rebuilt
    at call time from PINNeAPPle's own live preset registry and
    AST-scanned validation test files -- never a fabricated ontology or
    a stale snapshot.

convergence
    Mesh-independence / grid-convergence-study automation: Richardson
    extrapolation and Roache's (1994) Grid Convergence Index (GCI) from
    three systematically-refined solves, plus a solver-agnostic
    ``mesh_independence_study`` driver that calls an arbitrary
    ``solve_fn(resolution)`` across an ascending list of resolutions.
    Generic infrastructure only -- it never imports or knows about any
    specific PDE solver (FDM/FEM/LBM/etc.).

mms
    Code verification by the method of manufactured solutions: the source term
    that makes a chosen exact solution solve a given operator (derived in
    SymPy), the observed order of accuracy from three systematically-refined
    solves, and the registry of solver cases that run in CI (``CASES``) with
    the solvers still uncovered and why (``NOT_YET_COVERED``). Distinct from
    ``convergence``, which asks whether *this* result is mesh-independent.

physics_confidence_score
    A transparent, componentized aggregate confidence score built ONLY
    from real, already-executed checks a caller supplies (a
    ``PhysicsGuardrail`` report, a convergence-study ``ConvergenceResult``,
    real UQ calibration numbers, a benchmark comparison) -- never a
    check-running black box, never a fabricated number, and always paired
    with an explicit ``coverage`` fraction so a score built from a subset
    of the four possible checks can never be mistaken for one built from
    all of them. See that module's own docstring for the full
    anti-fabrication design rationale.

geometry_intelligence
    CAD/mesh -> semantic boundary regions -> boundary conditions. Two
    stage: real, deterministic normal-vector-similarity face segmentation
    + boundary-loop tracing + isoperimetric-quotient/axis-alignment
    heuristics (wall/opening/symmetry_plane candidates), then optional
    LLM semantic disambiguation ONLY for genuinely-ambiguous opening
    regions (a fixed, checked label/BC-type vocabulary -- hallucinated
    region ids/labels are rejected, never guessed at).

solver_orchestration
    Live introspection of which solver families (PINN, the classical
    FDM/FEM/FVM/LBM/... registry, OpenFOAM, FEniCS) are ACTUALLY runnable
    on this machine right now (never a hardcoded table), a
    documented-scope-matching recommendation heuristic that only ever
    recommends a family it just verified is available, and an honest
    numeric solver-vs-solver comparison (max/mean/RMSE) of two
    already-produced results.

uncertainty_inverse
    Wires PINNeAPPle's real UQ (``pinneapple_analysis.uncertainty``) and
    inverse-problem (``pinneapple_analysis.inverse_problems``) machinery
    end to end: ensemble/MC-dropout/decomposed/aleatoric uncertainty
    reporting (each field honestly ``None`` when that method's underlying
    class doesn't support it -- never fabricated), and inverse-parameter
    estimation via a real alternating field-training/parameter-fitting
    scheme (needed because the real solver only ever optimises a model's
    ``inverse_params``, never its field weights) with parametric-bootstrap
    parameter uncertainty.

pipeline
    ``analyze(description, ...)``: dimensional analysis, an LLM-drafted
    registered preset (``pinneapple_llm.draft_problem``), PINN training per
    candidate architecture, ``PhysicsGuardrail`` re-check and
    physics-aware selection (``rank_key``: trustworthy first, then the
    re-computed residual, then the loss), with a ``ProvenanceRecord``.

provenance
    A structured, JSON-serializable ``ProvenanceRecord`` for one analysis
    run -- problem description, drafted spec, architecture/training
    config, environment, and verification report -- so a run can be
    replayed or audited later. Intentionally a plain dataclass +
    ``to_dict()``/``save()``/``load()``, not a database model.

tool_recommendation
    The sibling of ``solver_orchestration`` for tools OUTSIDE PINNeAPPle:
    a small, explicitly-cited starter catalog of real, named CFD/FEM/
    multiphysics/meshing/visualization/UQ software (OpenFOAM, ANSYS,
    FEniCSx, a commercial multiphysics platform, a commercial CAE platform a commercial CFD platform, SU2, MOOSE, CalculiX, Gmsh,
    ParaView/PyVista, OpenTURNS), ranked against a ``ProblemSpec`` by
    documented scope match (never a live availability/license probe,
    never an accuracy claim -- see the module's own docstring for the
    full honesty scope).

architecture_recommendation
    Which PINNeAPPle neural architecture family to reach for FIRST, from
    a problem's real characteristics (data availability, whether a
    solver can generate more, cross-parameter/cross-geometry
    generalization needs, forward vs. inverse). A recommendation-BEFORE-
    you-train tool -- ``pinneapple_arena``'s ``physics_aware_rank()`` is
    the after-you've-tried-things empirical comparison this narrows the
    search space for, not a competitor to it.

architecture_critique
    A structured, checked-menu "adversarial review" of a proposed
    architecture/pipeline design -- an LLM playing skeptical Principal
    Engineer, forced to address every category in a fixed
    ``FAILURE_MODE_CHECKLIST`` (data leakage, shortcut learning,
    dimensional inconsistency, identifiability, extrapolation failure,
    unstable training, bad benchmark design, misleading metrics,
    malformed physics constraints, deployment dependency risk) with a
    verdict/severity drawn from a fixed vocabulary -- a hallucinated
    category, verdict, or severity is rejected, never silently accepted.

evidence_graph
    A run-level Evidence Graph -- ties one run's ``ProvenanceRecord``
    together with an optional ``PhysicsConfidenceScore`` and any
    ``ComparisonReport`` objects into one small, queryable claim ->
    evidence graph (``build_evidence_graph``), plus ``evidence_summary``
    and ``explain_trust`` (a plain-text "why trust this result" render).
    Distinct from ``knowledge_graph`` -- that module builds ONE graph of
    PINNeAPPle's general physics knowledge; this one builds a DIFFERENT
    graph per run, grounded only in that run's own already-computed
    evidence, never re-deriving or fabricating a new verdict.

geometry_ood_guardrail
    Is the input geometry itself the kind of shape a model/preset was ever
    trained or validated on? Real shape-feature extraction (centroid, bbox
    extent, PCA eigenvalues, surface area, aspect ratio, curvature proxy)
    plus a diagonal-Mahalanobis-distance density check
    (``GeometryOODGuardrail.fit()``/``.query()``) against a real reference
    set of geometries, feeding a fifth ``PhysicsConfidenceScore`` component
    (``geometry_ood``). Distinct from ``geometry_intelligence`` -- that
    module does semantic region/BC classification of a mesh's surfaces;
    this one asks whether the whole shape is anomalous. Concept adapted
    (not copied) from the reference operator framework's experimental geometry guardrail
    -- see the module's own docstring for the full design and its
    documented scope decision (diagonal Mahalanobis, not a full GMM/PCE).

latent_geometry_ood
    The same question as ``geometry_ood_guardrail``, asked from the other
    side of the same coin: a body's signed-distance field is compressed to
    a low-dimensional shape code (``pinneapple_design.geometry.shape_code``)
    and its full-covariance Mahalanobis distance (or a KDE) under the
    reference codes gives the p-value
    (``LatentGeometryOODGuardrail.fit()``/``.query()``), with the same
    ``warn_p``/``reject_p`` thresholds and the same result fields, so a
    caller can use either. ``compare_ood_scores`` scores both on the same
    reference meshes/fields, held-out bodies and foreign family, so the two
    AUCs come with their uncertainty and a paired difference. Measured on
    two families: see ``docs/guides/geometry_latent_codes.md``.
"""
from __future__ import annotations

from pinneapple_analysis.verification.architecture_critique import (
    FAILURE_MODE_CHECKLIST,
    AdversarialReviewReport,
    CritiqueFinding,
    run_adversarial_review,
)
from pinneapple_analysis.verification.architecture_recommendation import (
    ARCHITECTURE_CATALOG,
    ArchitectureCandidate,
    ArchitectureRecommendation,
    recommend_architecture,
)
from pinneapple_analysis.verification.asme_vv20 import (
    CredibilityMatrix,
    CredibilityResult,
    UncertaintyBudget,
    ValidationResult,
    validation,
    validation_from_gci,
    validation_report,
)
from pinneapple_analysis.verification.causal_discrepancy import (
    DiscrepancyModel,
    InterventionReport,
    InterventionRunResult,
    fit_discrepancy_model,
    run_intervention,
)
from pinneapple_analysis.verification.convergence import (
    ConvergenceResult,
    MeshIndependenceStudyResult,
    mesh_independence_study,
    richardson_extrapolate,
)
from pinneapple_analysis.verification.dimensional_analysis import (
    DimensionlessNumbers,
    classify_flow_regime,
    compute_dimensionless_numbers,
)
from pinneapple_analysis.verification.discrepancy_decomposition import (
    COMPONENTS,
    ComponentEstimate,
    DiscrepancyDecomposition,
    PointDecomposition,
    decompose_discrepancy,
)
from pinneapple_analysis.verification.evidence_graph import (
    build_evidence_graph,
    evidence_summary,
    explain_trust,
)
from pinneapple_analysis.verification.forecast_skill import (
    SkillResult,
    batch_means_ci,
    block_bootstrap_mean,
    block_bootstrap_ratio,
    skill_vs_lead,
)
from pinneapple_analysis.verification.geometry_intelligence import (
    BoundaryLoop,
    GeometryClassification,
    SurfaceRegion,
    classify_geometry,
)
from pinneapple_analysis.verification.geometry_ood_guardrail import (
    FEATURE_NAMES as GEOMETRY_OOD_FEATURE_NAMES,
)
from pinneapple_analysis.verification.geometry_ood_guardrail import (
    GeometryOODGuardrail,
    GeometryOODResult,
    default_reference_meshes,
    extract_geometry_features,
)
from pinneapple_analysis.verification.knowledge_graph import (
    build_knowledge_graph,
    explain_preset,
    find_presets_for_phenomenon,
    find_verified_equations,
    graph_stats,
)
from pinneapple_analysis.verification.latent_geometry_ood import (
    LatentGeometryOODGuardrail,
    LatentOODResult,
    auroc_with_ci,
    compare_ood_scores,
    outline_views,
)
from pinneapple_analysis.verification.mesh_intelligence import (
    MeshQualityReport,
    OrthogonalityResult,
    TriangleQualityStats,
    YPlusEstimate,
    assess_mesh_quality,
    estimate_required_first_cell_height,
)
from pinneapple_analysis.verification.mms import (
    CASES as MMS_CASES,
)
from pinneapple_analysis.verification.mms import (
    NOT_YET_COVERED as MMS_NOT_YET_COVERED,
)
from pinneapple_analysis.verification.mms import (
    GridSolution,
    ManufacturedSource,
    MMSResult,
    manufactured_source,
    mms_verify,
)
from pinneapple_analysis.verification.mms import (
    run_case as run_mms_case,
)
from pinneapple_analysis.verification.physics_confidence_score import (
    CalibrationSummary,
    ConfidenceComponent,
    PhysicsConfidenceScore,
    compute_physics_confidence,
    score_against_reference,
)
from pinneapple_analysis.verification.pipeline import (
    AnalysisResult,
    CandidateResult,
    analyze,
    rank_key,
)
from pinneapple_analysis.verification.provenance import ProvenanceRecord
from pinneapple_analysis.verification.solver_orchestration import (
    ComparisonReport,
    SolverRecommendation,
    compare_solvers,
    list_available_solver_families,
    select_solver_family,
)
from pinneapple_analysis.verification.tool_recommendation import (
    BUY_VS_BUILD_GUIDANCE,
    PLAYER_CATALOG,
    TOOL_CATALOG,
    ExternalTool,
    Player,
    ToolRecommendation,
    buy_vs_build_recommendation,
    get_player_for_tool,
    get_tools_by_category,
    list_buy_vs_build_needs,
    recommend_tools,
)
from pinneapple_analysis.verification.uncertainty_inverse import (
    InverseParamAdapter,
    InverseProblemResult,
    UncertaintyReport,
    quantify_uncertainty,
    solve_inverse_problem,
)

__all__ = [
    # ASME V&V 20 validation and the V&V 40 credibility block (#106)
    "UncertaintyBudget",
    "ValidationResult",
    "validation",
    "validation_from_gci",
    "validation_report",
    "CredibilityMatrix",
    "CredibilityResult",
    # dimensional_analysis
    "DimensionlessNumbers",
    "compute_dimensionless_numbers",
    "classify_flow_regime",
    # mesh_intelligence
    "TriangleQualityStats",
    "OrthogonalityResult",
    "YPlusEstimate",
    "MeshQualityReport",
    "estimate_required_first_cell_height",
    "assess_mesh_quality",
    # discrepancy_decomposition
    "COMPONENTS",
    "ComponentEstimate",
    "DiscrepancyDecomposition",
    "PointDecomposition",
    "decompose_discrepancy",
    # causal_discrepancy
    "InterventionRunResult",
    "InterventionReport",
    "run_intervention",
    "DiscrepancyModel",
    "fit_discrepancy_model",
    # knowledge_graph
    "build_knowledge_graph",
    "find_presets_for_phenomenon",
    "find_verified_equations",
    "explain_preset",
    "graph_stats",
    # mms (code verification by manufactured solutions)
    "MMSResult",
    "MMS_CASES",
    "MMS_NOT_YET_COVERED",
    "GridSolution",
    "ManufacturedSource",
    "manufactured_source",
    "mms_verify",
    "run_mms_case",
    # convergence
    "ConvergenceResult",
    "MeshIndependenceStudyResult",
    "richardson_extrapolate",
    # forecast_skill
    "SkillResult",
    "skill_vs_lead",
    "block_bootstrap_mean",
    "block_bootstrap_ratio",
    "batch_means_ci",
    "mesh_independence_study",
    # physics_confidence_score
    "ConfidenceComponent",
    "CalibrationSummary",
    "PhysicsConfidenceScore",
    "compute_physics_confidence",
    "score_against_reference",
    # geometry_intelligence
    "BoundaryLoop",
    "SurfaceRegion",
    "GeometryClassification",
    "classify_geometry",
    # solver_orchestration
    "list_available_solver_families",
    "SolverRecommendation",
    "select_solver_family",
    "ComparisonReport",
    "compare_solvers",
    # uncertainty_inverse
    "UncertaintyReport",
    "InverseProblemResult",
    "InverseParamAdapter",
    "quantify_uncertainty",
    "solve_inverse_problem",
    # provenance
    "ProvenanceRecord",
    # pipeline
    "AnalysisResult",
    "CandidateResult",
    "analyze",
    "rank_key",
    # tool_recommendation
    "ExternalTool",
    "TOOL_CATALOG",
    "ToolRecommendation",
    "recommend_tools",
    "get_tools_by_category",
    "Player",
    "PLAYER_CATALOG",
    "get_player_for_tool",
    "BUY_VS_BUILD_GUIDANCE",
    "buy_vs_build_recommendation",
    "list_buy_vs_build_needs",
    # architecture_recommendation
    "ArchitectureCandidate",
    "ARCHITECTURE_CATALOG",
    "ArchitectureRecommendation",
    "recommend_architecture",
    # architecture_critique
    "FAILURE_MODE_CHECKLIST",
    "CritiqueFinding",
    "AdversarialReviewReport",
    "run_adversarial_review",
    # evidence_graph
    "build_evidence_graph",
    "evidence_summary",
    "explain_trust",
    # geometry_ood_guardrail
    "GEOMETRY_OOD_FEATURE_NAMES",
    "extract_geometry_features",
    "GeometryOODResult",
    "GeometryOODGuardrail",
    "default_reference_meshes",
    # latent shape density: the same geometry-OOD question from a shape code (#637)
    "LatentGeometryOODGuardrail",
    "LatentOODResult",
    "outline_views",
    "compare_ood_scores",
    "auroc_with_ci",
]
