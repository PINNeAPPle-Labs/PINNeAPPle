"""FEniCS integration for PINNeAPPle.

This subpackage wraps pinneapple_solvers.fenics_bridge (low-level FEM) and adds
a workflow layer with structured configuration and UPD packaging.

Quick start
-----------
>>> from pinneapple_simulation.external_solvers.fenics import FEniCSConfig, solve_and_package
>>> cfg = FEniCSConfig(
...     pde="heat_equation_steady",
...     domain={"type": "rectangle", "x": [0, 1], "y": [0, 1], "nx": 32, "ny": 32},
...     bcs=[{"type": "dirichlet", "boundary": "left", "value": 0.0},
...          {"type": "dirichlet", "boundary": "right", "value": 1.0}],
...     params={"k": 1.0},
... )
>>> sample = solve_and_package(cfg)

For broad native DOLFINx configurations (2/3-D, transient/steady scalar diffusion,
elasticity, tagged meshes and mixed boundary conditions), use the
:func:`solve_native` entry point and typed problem dataclasses below.

For legacy parametric sweeps:
>>> from pinneapple_simulation.external_solvers.fenics import FEniCSWorkflow
>>> samples = FEniCSWorkflow(cfg).sweep({"k": [0.5, 1.0, 2.0, 5.0]})
"""
from .native import (
    AffineConductivity,
    FenicsBoxMesh,
    FenicsElasticBoundary,
    FenicsElasticityProblem,
    FenicsLinearOptions,
    FenicsNativeResult,
    FenicsScalarBoundary,
    FenicsScalarProblem,
    FenicsTaggedMesh,
    FenicsTimeGrid,
    PolynomialTerm,
    ScalarPolynomial,
    solve_native,
)
from .solver import (
    FEniCSConfig,
    FEniCSUnavailable,
    FEniCSWorkflow,
    dof_to_upd,
    problem_spec,
    solve_and_package,
)

__all__ = [
    "FEniCSConfig",
    "FEniCSUnavailable",
    "problem_spec",
    "solve_and_package",
    "dof_to_upd",
    "FEniCSWorkflow",
    "AffineConductivity",
    "FenicsBoxMesh",
    "FenicsElasticBoundary",
    "FenicsElasticityProblem",
    "FenicsLinearOptions",
    "FenicsNativeResult",
    "FenicsScalarBoundary",
    "FenicsScalarProblem",
    "FenicsTaggedMesh",
    "FenicsTimeGrid",
    "PolynomialTerm",
    "ScalarPolynomial",
    "solve_native",
]
