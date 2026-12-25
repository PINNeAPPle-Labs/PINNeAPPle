# Native optional Julia flow and network packages

PINNeAPPle already has a shared `juliacall` SciML bridge for DifferentialEquations,
ForwardDiff and ModelingToolkit. The two additional native package adapters below
run in a **separate opt-in Julia project** to avoid changing the dependency
resolution or startup behavior of existing SciML users. Ordinary installation
and imports launch no Julia process.

| Package | Native adapter | Scope |
|---|---|---|
| [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) (MIT) | periodic_shear_flow | 2-D periodic incompressible viscous flow, prescribed shear initial data |
| [NetworkDynamics.jl](https://github.com/JuliaDynamics/NetworkDynamics.jl) (MIT) | passive_thermal_network | closed passive linear lumped heat network, arbitrary validated simple undirected topology |
| [OrdinaryDiffEqTsit5.jl](https://github.com/SciML/OrdinaryDiffEq.jl) | thermal time integration | adaptive ordinary differential equation integrator |
| [Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl) | candidate, not integrated | ocean/climate flow |
| [Gridap.jl](https://github.com/gridap/Gridap.jl) | candidate, not integrated | finite element multiphysics |

The adapters call native package methods. They do not replace Julia with NumPy,
run arbitrary caller-provided Julia code, or silently fall back to another solver.
No compatibility with a third-party SDK, commercial CFD, arbitrary geometry, or
industrial validation is claimed.

## Setup and public CLI

Install Julia 1.10+ separately (https://julialang.org/downloads/). The optional
project lists version requirements without imposing an installation on current
users. Do not use a project from an untrusted source. From a checkout or installed
Python package:

```bash
python -c 'from pinneapple_simulation.julia.packages import PROJECT; print(PROJECT)'
mkdir -p julia-physics-env
cp "$(python -c 'from pinneapple_simulation.julia.packages import PROJECT; print(PROJECT)')" julia-physics-env/Project.toml
julia --startup-file=no --project=julia-physics-env -e 'using Pkg; Pkg.instantiate()'
python -m pinneapple_simulation.julia.package_demo --project julia-physics-env --out julia-results
```

Keep the resolved Manifest.toml with your results for reproducibility. Choose
the executable explicitly with `--julia /path/to/julia` and increase `--timeout`
for slow initial precompilation. Failure to start Julia, missing packages, timeout,
or solver errors are explicit failures, not an alternative numerical estimate.

## Python call

```python
from pinneapple_simulation.julia.packages import (
    PackageRuntime, periodic_shear_flow, passive_thermal_network,
)
runtime = PackageRuntime("julia-physics-env")
flow = periodic_shear_flow(runtime, n=32, reynolds=100, end_time=0.5)
thermal = passive_thermal_network(
    runtime, capacity=[100,150,90], temperature=[350,300,280],
    edges=[[0,1],[1,2]], conductance=[9,5], end_time=20, n_points=101,
)
```

Flow outputs are nondimensional: coordinates at cell centers, velocities averaged
from faces, and actual MAC flux divergence. The exact periodic shear-wave solution
decays as exp(-4π² t/Re). Because WaterLily steps to or beyond the requested
time, the reference uses the **actual returned time**. This is a restricted
manufactured case, not a generic CFD frontend. The thermal network has SI units
(K, J/K, W/K, W, seconds), zero-based edge indices, signed heat flows from source
to destination, adaptive Tsit5 integration, and one temperature per vertex.
It has no pumps, phase change, flow-induced convection, or experimental calibration.
An independent SciPy matrix exponential checks the linear reference, and component
heat conservation, maximum principle, and absolute temperature errors are reported.

The CLI exports compressed NPZ data and JSON metrics with actual runtime/package
versions. These are ordinary typed numeric arrays that downstream PINNeAPPle
verification/data tooling can consume. No automatic VeriPhysics certification/UQ
is issued: these are deterministic numerical checks for specified equations.

## Tests

```bash
pytest tests/test_julia_physics_packages.py
PINNEAPPLE_JULIA_PHYSICS_PROJECT=julia-physics-env \
    PINNEAPPLE_JULIA_EXE=julia pytest tests/test_julia_physics_packages.py
```

Native tests are opt-in; when requested, package load or execution failure fails
the test rather than marking it as a pass. The first call into a fresh environment
can take several minutes to compile the native packages.
