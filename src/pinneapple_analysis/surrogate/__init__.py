"""Surrogate models from simulation results: select, compare at equal budget, measure on unseen data, package.

>>> from pinneapple_analysis import surrogate
>>> data = surrogate.examples.airfoil_rans()                 # OpenFOAM RANS campaign, Cl and Cd
>>> study = surrogate.run_study(data, budget=5.0, seeds=2)   # every applicable method, same splits and budget
>>> study.best, study.ranking("test"), study.trust["decision"]
>>> study.model.predict({"T0": 0.15, ..., "alpha_deg": 4.0})  # outputs + per-row OOD assessment
>>> study.model.save("model_dir")

Modules: ``geometry`` (the geometry-agnostic families — Transolver, PointNet — behind ``fit``/``predict``),
``data`` (tables and arrays -> ``SurrogateData``), ``splits`` (held-out and distribution-shift splits),
``methods`` (ridge, gp, gbt, mlp, fno, deeponet, pinn and when each applies), ``pde`` (declared equations for the
PINN), ``limits`` (validity bounds, OOD gate, error concentration), ``model`` (``SurrogateModel``), ``study``
(``run_study``), ``examples`` (datasets that need no download), ``contracts`` (``DatasetSpec``, ``ModelRef``,
``StudyResult`` of ``pinneapple_data.contracts``; imported on use). Needs ``pip install "pinneapple[surrogate]"``
(scikit-learn; Parquet, HDF5 and ONNX support).
"""
from . import deploy, examples
from .calibration import CalibrationResult, fine_tune_real
from .data import (
    SurrogateData,
    field_columns,
    from_arrays,
    from_snapshots,
    from_table,
    grid_coords,
    inspect_table,
    read_table,
    snapshot_values,
)
from .defect_correction import (
    BUILTIN_REACTIONS,
    BoundarySpec,
    DefectComparisonResult,
    DefectConfig,
    DefectCorrectionResult,
    DefectDiagnostics,
    DefectIterationRecord,
    FrozenSurrogateCorrector,
    SemilinearParabolicProblem,
    compute_defect,
    correct_semilinear_parabolic,
    evaluate_defect_correction,
)
from .defect_families import (
    BUILTIN_COUPLED_REACTIONS,
    Burgers1DProblem,
    CoupledReactionDiffusion1DProblem,
    DefectProblemProtocol,
    Elliptic2DProblem,
    FrozenMultiFamilyCorrector,
    run_defect_correction,
)
from .defect_integration import (
    ConservationDiagnostics,
    GraphEllipticProblem,
    ProfiledDefectResult,
    defect_correction_to_trust_report,
    measure_conservation_drift,
    problem_from_pde_declaration,
    problem_from_physical_problem,
    run_defect_correction_profiled,
)
from .geometry import (
    FAMILIES,
    GeometryEvaluation,
    GeometryPrediction,
    GeometrySample,
    GeometrySurrogate,
    available_families,
    build_geometry_surrogate,
    samples_from_panel,
)
from .limits import OODGate, limitations
from .methods import CANDIDATES, applicable, candidate_ids
from .model import MODEL_KIND, SurrogateModel
from .pde import PDE_TYPES, parse_pde
from .search import HybridSearchResult, hybrid_search, real_data_splits
from .splits import Splits, make_splits
from .study import DEFAULT_TARGETS, StudyResult, evaluate, run_study

ENCODERS = ("mlp", "rbf_kan", "fourier")
__all__ = ["SurrogateData", "read_table", "from_table", "from_arrays", "field_columns", "inspect_table", "grid_coords",
           "from_snapshots", "snapshot_values", "Splits", "make_splits",
           "CANDIDATES", "applicable", "candidate_ids", "PDE_TYPES", "parse_pde", "OODGate", "limitations",
           "SurrogateModel", "MODEL_KIND", "run_study", "StudyResult", "evaluate", "DEFAULT_TARGETS",
           "examples", "ENCODERS", "deploy",
           # surrogates que aprendem na própria forma (#293)
           "GeometrySample", "GeometryPrediction", "GeometryEvaluation", "GeometrySurrogate",
           "build_geometry_surrogate", "available_families", "samples_from_panel", "FAMILIES",
           # a busca híbrida em dados reais e o que ela devolve
           "HybridDeepONet", "RBFKANLayer", "HybridSearchResult", "hybrid_search",
           "real_data_splits", "CalibrationResult", "fine_tune_real",
           # inference-time physics-constrained PDE defect correction (#3662)
           "BUILTIN_REACTIONS", "BoundarySpec", "DefectComparisonResult", "DefectConfig",
           "DefectCorrectionResult", "DefectDiagnostics", "DefectIterationRecord",
           "FrozenSurrogateCorrector", "SemilinearParabolicProblem",
           "compute_defect", "correct_semilinear_parabolic", "evaluate_defect_correction",
           # Pass 2 PDE families (#3662)
           "BUILTIN_COUPLED_REACTIONS", "Burgers1DProblem",
           "CoupledReactionDiffusion1DProblem", "DefectProblemProtocol",
           "Elliptic2DProblem", "FrozenMultiFamilyCorrector", "run_defect_correction",
           # Pass 3 graph/FEM family, profiling & native PINNeAPPle bridges (#3662)
           "ConservationDiagnostics", "GraphEllipticProblem", "ProfiledDefectResult",
           "defect_correction_to_trust_report", "measure_conservation_drift",
           "problem_from_pde_declaration", "problem_from_physical_problem",
           "run_defect_correction_profiled"]


def __getattr__(name: str):
    """Keep PyTorch optional for table inspection and classical ML workflows."""
    if name in ("HybridDeepONet", "RBFKANLayer"):
        from .hybrid import HybridDeepONet, RBFKANLayer
        return {"HybridDeepONet": HybridDeepONet, "RBFKANLayer": RBFKANLayer}[name]
    raise AttributeError(name)
