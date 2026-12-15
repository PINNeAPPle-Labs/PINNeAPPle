"""Physics-guided design optimization pipeline.

Provides a closed-loop optimizer that:
1. Parametrizes design space (via ParamSpace)
2. Evaluates physics with a surrogate model (FNO / MLP / any nn.Module)
3. Optimizes design via gradient / Bayesian / evolutionary methods
4. Optionally refines with PINNs
5. Handles multi-objective optimization with Pareto fronts
6. Runs design studies (:mod:`.study`, :mod:`.methods`): black-box and gradient methods on one problem
   description and one evaluation budget, high-fidelity verification and active learning (:mod:`.verify`),
   method comparison (:mod:`.compare`), presets built from library physics (:mod:`.presets`)

Quick start::

    from pinneapple_design.design_optimizer import DesignOptLoop, DesignOptConfig, PhysicsSurrogate
    from pinneapple_design.design_optimizer import DragObjective, BoxConstraint, ConstraintSet
    from pinneapple_design.geometry.optimize.loop import ParamSpace

    space = ParamSpace(
        bounds={"chord": (0.5, 2.0), "camber": (0.0, 0.3), "thickness": (0.05, 0.3)},
        x0={"chord": 1.0, "camber": 0.1, "thickness": 0.1},
    )

    surrogate = PhysicsSurrogate.build_mlp(in_dim=3, out_dim=32)
    objective = DragObjective()
    constraints = ConstraintSet()
    constraints.add(BoxConstraint(
        theta_min=torch.tensor([0.5, 0.0, 0.05]),
        theta_max=torch.tensor([2.0, 0.3, 0.3]),
    ))

    loop = DesignOptLoop(space, surrogate, objective, constraints=constraints)
    result = loop.run()
    print(result.summary())
    result.plot_convergence()
"""
from .adjoint import (
    ContinuousAdjointSolver,
    DragAdjointObjective,
    ShapeParametrization,
    naca_parametric,
)
from .compare import MethodComparison, compare_methods
from .constraints import (
    BoxConstraint,
    ConstraintBase,
    ConstraintSet,
    GeometricConstraint,
    ManufacturabilityConstraint,
    MassConservationConstraint,
)
from .evaluators import CommandEvaluator, TorchModuleEvaluator, ZooEvaluator, from_model_ref
from .methods import METHODS, OptimizationResult, available_methods, run
from .objective import (
    CompositeObjective,
    DragObjective,
    ObjectiveBase,
    StructuralObjective,
    ThermalEfficiencyObjective,
    WeightMinimizationObjective,
)
from .optimizer import (
    BayesianDesignOptimizer,
    DesignOptimizerConfig,
    EvolutionaryDesignOptimizer,
    GradientDesignOptimizer,
    OptState,
    ParamSpace,
)
from .pareto import ParetoFront, compute_pareto_front, pareto_dominates, representatives
from .pipeline import DesignOptConfig, DesignOptLoop, DesignOptResult
from .quality_diversity import (
    BaselineSearch,
    BehaviourAxis,
    BehaviourSpace,
    DiversityReport,
    Elite,
    EliteArchive,
    Evaluation,
    FailingCell,
    FailureRegion,
    QDConfig,
    QDSearchResult,
    QualityDiversitySearch,
    descriptor_axes,
    descriptor_vector,
    find_failure_region,
    latin_hypercube,
    plot_archive,
    uniform_search,
)
from .refinement import PINNRefinement, RefinementConfig, RefinementResult
from .report import (
    DESIGN_FILES,
    chart_points,
    designs_frame,
    model_ref_for_surrogate,
    study_result,
    surrogate_from_table,
    table_evaluator,
    to_parameter_space,
    verify_front,
    verify_uploaded_results,
    write_design_files,
)
from .robust import (
    RobustPareto,
    RobustSolution,
    chance_constrained,
    mean_plus_k_sigma,
    pareto_with_uncertainty,
    reliability_based,
    verify_robust,
)
from .spec import SpecError, problem_from_spec, reference_for_spec, zoo_problem
from .study import (
    Constraint,
    DesignProblem,
    DesignSpace,
    Evaluations,
    Evaluator,
    FunctionEvaluator,
    Objective,
    Variable,
    constants_of,
    feasibility_report,
    hypervolume,
)
from .surrogate import PhysicsSurrogate, SurrogateConfig
from .survivors import TRUST_LEVELS, TrustVerdict, constrained_select, trust_aware_survivors
from .verify import (
    ActiveLearningResult,
    GPSurrogate,
    VerificationReport,
    select_candidates,
    surrogate_assisted,
    verify_candidates,
)

__all__ = [
    # Adjoint shape optimisation (Feature 16)
    "ShapeParametrization",
    "ContinuousAdjointSolver",
    "DragAdjointObjective",
    "naca_parametric",
    # Pareto / multi-objective
    "ParetoFront", "pareto_dominates", "compute_pareto_front", "representatives",
    # trust-aware survivor selection (#297): see .trust_survivors for the decision and its measurements
    "TRUST_LEVELS", "TrustVerdict", "constrained_select", "trust_aware_survivors",
    # robust design under uncertainty (#80)
    "RobustSolution", "RobustPareto", "mean_plus_k_sigma", "chance_constrained", "reliability_based",
    "verify_robust", "pareto_with_uncertainty",
    "ObjectiveBase", "DragObjective", "ThermalEfficiencyObjective",
    "StructuralObjective", "WeightMinimizationObjective", "CompositeObjective",
    "ConstraintBase", "BoxConstraint", "MassConservationConstraint",
    "GeometricConstraint", "ManufacturabilityConstraint", "ConstraintSet",
    "SurrogateConfig", "PhysicsSurrogate",
    "ParamSpace", "OptState",
    "DesignOptimizerConfig", "GradientDesignOptimizer",
    "BayesianDesignOptimizer", "EvolutionaryDesignOptimizer",
    "RefinementConfig", "PINNRefinement", "RefinementResult",
    "DesignOptConfig", "DesignOptResult", "DesignOptLoop",
    # Design studies: one problem description, many methods, high-fidelity verification
    "Variable", "DesignSpace", "Objective", "Constraint", "Evaluator", "FunctionEvaluator", "DesignProblem",
    "Evaluations", "feasibility_report", "hypervolume", "constants_of",
    "METHODS", "OptimizationResult", "available_methods", "run",
    "select_candidates", "verify_candidates", "VerificationReport", "GPSurrogate", "surrogate_assisted",
    "ActiveLearningResult", "MethodComparison", "compare_methods",
    "ZooEvaluator", "TorchModuleEvaluator", "CommandEvaluator", "from_model_ref",
    "to_parameter_space", "designs_frame", "study_result", "surrogate_from_table", "model_ref_for_surrogate",
    "table_evaluator", "verify_front", "write_design_files", "chart_points", "verify_uploaded_results", "DESIGN_FILES",
    "SpecError", "problem_from_spec", "reference_for_spec", "zoo_problem",
    # Quality-diversity: a map of designs, and the map of where a model fails (#354)
    "BehaviourAxis", "BehaviourSpace", "descriptor_vector", "descriptor_axes", "Evaluation", "Elite",
    "DiversityReport", "EliteArchive", "QDConfig", "QDSearchResult", "QualityDiversitySearch", "BaselineSearch",
    "latin_hypercube", "uniform_search", "FailingCell", "FailureRegion", "find_failure_region", "plot_archive",
]
