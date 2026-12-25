"""The shared Julia bridge (#506): one lazy session, one pinned environment, and SciML behind it.

Everything that runs Julia in PINNeAPPle goes through this package, so Julia starts once per process and the pinned
environment (:file:`Project.toml`, shipped in the wheel) is installed once instead of per integration:

    from pinneapple_simulation.julia import julia_available, session

    julia_available()                          # False (no side effects) when juliacall is not installed
    jl = session("DifferentialEquations")       # starts Julia; first use installs the pin with a progress message
    jl.version, jl.resolved_versions()          # what actually runs here, read from the resolved Manifest.toml

The SciML halves:

* :mod:`pinneapple_simulation.julia.ode` -- DifferentialEquations.jl behind
  ``integrate(..., backend="julia", alg="Rodas5P")``
  (:func:`pinneapple_simulation.numerical_solvers.ode_integrate.integrate`), with forward sensitivities;
* :mod:`pinneapple_simulation.julia.modelingtoolkit` -- an acausal thermal-fluid circuit built from components,
  simulated, swept into a dataset, and compared with the same circuit written in Modelica.

The optional :mod:`pinneapple_simulation.julia.packages` adapters use a separate user-selected Julia project
for WaterLily and NetworkDynamics, without changing the shared SciML session.
The CFD solvers of #484 reuse :func:`session` and nothing else from here.
"""
from __future__ import annotations

from .arrays import canonical, is_canonical, state_matrix, to_julia, to_numpy
from .ode import (
    JULIA_SOURCE,
    JuliaSensitivityUnsupported,
    available,
    capabilities,
    integrate_expression,
    integrate_python,
    known_algorithms,
)
from .packages import PackageRuntime, periodic_shear_flow, passive_thermal_network
from .runtime import (
    SHIPPED_PROJECT,
    JuliaNotAvailable,
    JuliaSession,
    environment_dir,
    julia_available,
    julia_version,
    manifest_path,
    project_requirements,
    reset_session,
    session,
)

__all__ = [
    "JULIA_SOURCE",
    "PackageRuntime",
    "periodic_shear_flow",
    "passive_thermal_network",
    "SHIPPED_PROJECT",
    "JuliaNotAvailable",
    "JuliaSession",
    "JuliaSensitivityUnsupported",
    "available",
    "canonical",
    "capabilities",
    "environment_dir",
    "integrate_expression",
    "integrate_python",
    "is_canonical",
    "julia_available",
    "julia_version",
    "known_algorithms",
    "manifest_path",
    "project_requirements",
    "reset_session",
    "session",
    "state_matrix",
    "to_julia",
    "to_numpy",
]
