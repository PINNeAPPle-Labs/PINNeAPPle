# Native optional Gridap finite elements

[Gridap.jl](https://github.com/gridap/Gridap.jl) (MIT) is a native Julia finite
element toolkit. This adapter uses its conforming bilinear Q1 FE spaces, actual
weak-form assembly and linear solve on a rectangular Cartesian mesh. The
case `rectangle_heat` solves steady isotropic conduction with a manufactured
volumetric source and constant-temperature boundary. It is a numerical
reference study, not a general-purpose FEA bridge or experimentally validated
case. It reuses the native package runner from the WaterLily/NetworkDynamics
adapter and has its own explicitly selected Julia project. No existing Julia
SciML or optional package environment is modified.

## Setup

```bash
mkdir -p julia-gridap-env
cp "$(python -c 'from pinneapple_simulation.julia.gridap import PROJECT; print(PROJECT)')" julia-gridap-env/Project.toml
julia --startup-file=no --project=julia-gridap-env -e 'using Pkg; Pkg.instantiate()'
```

Keep the resolved Manifest.toml with numerical evidence. Use a trusted project
and local runtime. The first run may compile dependencies for several minutes.

```python
from pinneapple_simulation.julia import PackageRuntime
from pinneapple_simulation.julia.gridap import rectangle_heat
runtime = PackageRuntime("julia-gridap-env", timeout=900)
result = rectangle_heat(runtime, nx=16, ny=16, length=1.5, height=.75)
```

The exact field elevation is A sin(πx/L) sin(πy/H) above ambient. Native
Gridap assembles the PDE with source kπ²(L⁻²+H⁻²) times this elevation. The
reported relative L2 elevation error uses native quadrature and avoids hiding
temperature variation beneath absolute ambient temperature. Exported arrays are
cell-center sample coordinates [m], temperatures [K], volumetric source [W/m³]
and independent exact temperatures. The source integral is independently checked
against 4kA(H/L+L/H), per unit depth. Raw finite-element outward conductive flux is
integrated along the boundary; it is not a conservative flux reconstruction and
is expected to converge rather than close exactly on coarse grids.

Unsupported arbitrary forcing, geometry, mixed boundaries and material models
are outside this adapter; errors are explicit and no numerical fallback occurs.

```bash
PINNEAPPLE_JULIA_GRIDAP_PROJECT=julia-gridap-env pytest tests/test_julia_gridap.py
```
