"""pinneapple_simulation — Physics simulation back-ends and data generation.

Sub-modules
-----------
numerical_solvers  (was pinneapple_solvers)
    PDE solvers (FDM, FEM, CFD): HeatConduction3D, NavierStokes3D,
    LidDrivenCavitySolver3D, ChannelFlowSolver3D, ElasticWave3D.
    Optional bridges to OpenFOAM and FEniCS. SolverRegistry, generate_pinn_dataset.
    CAD-to-CFD pipeline (CADToCFDPipeline).

granular
    Discrete element solver for convex polyhedra and spheres with volume-based contact:
    World, Material, ForceModel, ConvexPolyhedron, bonds and fragment statistics, the
    rotating drum (power draw), the impulse wear law and fluid drag. See docs/granular_dem.md.

particle_dynamics  (was pinneapple_dynamics)
    Differentiable particle / continuum dynamics: rigid-body (RigidBody,
    RigidBodySystem), MPM (MPMSimulator), SPH (SPHParticles). All in pure
    PyTorch for autograd compatibility.

external_solvers   (was pinneapple_integrations)
    External tool bridges: OpenFOAM case staging & field extraction, a numerical-computing environment
    engine wrapper, Modelica / FMU simulation (via fmpy / OMPython), FEniCS
    workflow. All optional — graceful degradation when tool not installed.

Integration helpers
-------------------
``simulate(scenario, ...)``
    Dispatch function: routes to the appropriate solver/simulator based on
    scenario string (``"heat_3d"``, ``"ns_3d"``, ``"mpm"``, ``"sph"``, …).
``generate_data(scenario, n_samples, ...)``
    Generates a dataset of trajectories using the matching solver.

Usage
-----
>>> from pinneapple_simulation import simulate, generate_data, HeatConduction3D
>>> output = simulate("heat_3d", t_end=1.0, nx=32, ny=32, nz=32)
>>> dataset = generate_data("ns_3d", n_samples=50)
"""
from __future__ import annotations

from typing import Any

# ── sub-modules (new descriptive names) ───────────────────────────────────────
from . import external_solvers, granular, numerical_solvers, particle_dynamics

# ── particle_dynamics re-exports ──────────────────────────────────────────────
# ── external_solvers re-exports ───────────────────────────────────────────────
from .external_solvers import (
    CaseDesign,
    CaseFamily,
    DesignParameter,
    FEniCSConfig,
    FEniCSWorkflow,
    FieldStatistics,
    FMUSimConfig,
    # Optional (may be None)
    MATLABEngine,
    OMSimConfig,
    # OpenFOAM
    OpenFOAMCaseTemplate,
    OpenFOAMRunConfig,
    TemplateError,
    available_times,
    dof_to_upd,
    export_bundle,
    field_statistics,
    fmu_to_upd,
    generate_case_family,
    latest_time,
    load_mat,
    mat_to_upd,
    modelica_result_to_upd,
    om_to_upd,
    openfoam_case_to_upd,
    read_sampled_scalar_field,
    run_matlab_function,
    run_matlab_script,
    run_openfoam_case,
    run_sampling,
    save_mat,
    simulate_fmu,
    simulate_openmodelica,
    solve_and_package,
    stage_case_for_scenario,
    write_sample_dict_cloud,
)

# ── numerical_solvers re-exports ──────────────────────────────────────────────
from .numerical_solvers import (
    CADToCFDPipeline,
    CFDMesh,
    ChannelFlowConfig3D,
    ChannelFlowSolver3D,
    ElasticWave3D,
    ElasticWaveConfig3D,
    HeatConduction3D,
    HeatConfig3D,
    LidDrivenCavityConfig3D,
    LidDrivenCavitySolver3D,
    NavierStokes3D,
    NavierStokesConfig3D,
    NSFlowSolver,
    SolverBase,
    SolverCatalog,
    SolverOutput,
    SolverOutput3D,
    SolverRegistry,
    SolverSpec,
    fenics_available,
    generate_pinn_dataset,
    openfoam_available,
    register_all,
)
from .particle_dynamics import (
    MPMSimulator,
    MPMState,
    ParticleSystem,
    RigidBody,
    RigidBodyState,
    RigidBodySystem,
    SPHParticles,
)

# ── FMI export (a surrogate or a closed-form engine as an FMI 2.0 Co-Simulation FMU) ──
try:
    from . import fmi
    from .fmi import ExportedFMU, Validity, Variable, export_fmu
except ImportError:                      # pragma: no cover - the module itself only needs numpy
    fmi = None                          # type: ignore
    ExportedFMU = None                  # type: ignore
    Variable = None                     # type: ignore
    Validity = None                     # type: ignore
    export_fmu = None                   # type: ignore

# ── Scenario registry ──────────────────────────────────────────────────────────
_SCENARIO_MAP: dict[str, Any] = {
    "heat_3d":    HeatConduction3D,
    "ns_3d":      NavierStokes3D,
    "elastic_3d": ElasticWave3D,
    "lid_cavity": LidDrivenCavitySolver3D,
    "channel_3d": ChannelFlowSolver3D,
    "mpm":        MPMSimulator,
    "sph":        SPHParticles,
    "rigid":      RigidBodySystem,
}


def simulate(scenario: str, **kwargs) -> Any:
    """Run a named physics scenario and return its output.

    Parameters
    ----------
    scenario : str — one of ``"heat_3d"``, ``"ns_3d"``, ``"elastic_3d"``,
               ``"lid_cavity"``, ``"channel_3d"``, ``"mpm"``, ``"sph"``, ``"rigid"``
    """
    if scenario not in _SCENARIO_MAP:
        raise ValueError(f"Unknown scenario '{scenario}'. Available: {list(_SCENARIO_MAP)}")
    cls = _SCENARIO_MAP[scenario]
    instance = cls(**{k: v for k, v in kwargs.items() if not k.startswith("run_")})
    if hasattr(instance, "run"):
        return instance.run(**{k[4:]: v for k, v in kwargs.items() if k.startswith("run_")})
    return instance


def generate_data(scenario: str, n_samples: int = 10, **kwargs) -> list:
    """Generate a list of simulation outputs for training data."""
    return [simulate(scenario, **kwargs) for _ in range(n_samples)]


# Optional re-exports: the ``as`` alias is what tells a linter these are exported on purpose, and the guard is why
# they are not in ``__all__`` -- a name that may be missing must not be in ``import *``.
try:
    from .numerical_solvers import OpenFOAMBridge as OpenFOAMBridge
    from .numerical_solvers import extract_fields as extract_fields
    from .numerical_solvers import generate_case as generate_case
    from .numerical_solvers import openfoam_to_dataset as openfoam_to_dataset
    from .numerical_solvers import run_openfoam as run_openfoam
except ImportError:
    pass

try:
    from .numerical_solvers import FEnicsBridge as FEnicsBridge
except ImportError:
    pass

# backward-compat aliases: the sub-modules under their old names, assigned after the imports so that the import
# block above stays one block
solvers      = numerical_solvers
dynamics     = particle_dynamics
integrations = external_solvers

__all__ = [
    # Sub-modules (new names)
    "numerical_solvers", "particle_dynamics", "external_solvers", "granular",
    # Sub-modules (old aliases — backward compat)
    "solvers", "dynamics", "integrations",
    # Integration
    "simulate", "generate_data",
    # numerical_solvers
    "SolverBase", "SolverOutput",
    "SolverRegistry", "SolverSpec", "register_all", "SolverCatalog",
    "generate_pinn_dataset", "openfoam_available", "fenics_available",
    "CFDMesh", "NSFlowSolver", "CADToCFDPipeline",
    "SolverOutput3D",
    "HeatConfig3D", "HeatConduction3D",
    "NavierStokesConfig3D", "NavierStokes3D",
    "ElasticWaveConfig3D", "ElasticWave3D",
    "LidDrivenCavityConfig3D", "LidDrivenCavitySolver3D",
    "ChannelFlowConfig3D", "ChannelFlowSolver3D",
    # particle_dynamics
    "RigidBody", "RigidBodyState", "RigidBodySystem",
    "MPMSimulator", "MPMState",
    "ParticleSystem", "SPHParticles",
    # external_solvers
    "OpenFOAMCaseTemplate", "stage_case_for_scenario",
    "OpenFOAMRunConfig", "run_openfoam_case",
    "write_sample_dict_cloud", "run_sampling",
    "read_sampled_scalar_field", "export_bundle", "openfoam_case_to_upd",
    "generate_case_family", "CaseFamily", "CaseDesign", "DesignParameter", "TemplateError",
    "field_statistics", "FieldStatistics", "available_times", "latest_time",
    "MATLABEngine", "run_matlab_script", "run_matlab_function",
    "load_mat", "save_mat", "mat_to_upd",
    "FMUSimConfig", "simulate_fmu", "fmu_to_upd",
    "OMSimConfig", "simulate_openmodelica", "om_to_upd", "modelica_result_to_upd",
    "FEniCSConfig", "solve_and_package", "dof_to_upd", "FEniCSWorkflow",
    # FMI export
    "fmi", "ExportedFMU", "Variable", "Validity", "export_fmu",
]
