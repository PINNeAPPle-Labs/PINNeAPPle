# Native DOLFINx configurable simulation workflow

Use the opt-in `pinneapple_simulation.external_solvers.fenics.solve_native` API
to configure DOLFINx simulations rather than selecting one hard-coded preset.
This is complementary to the existing FEniCS workflow and the
`pp.solve(..., method="reference", solver_config={"name": "fenics", ...})`
rectangle adapter. Those contracts remain unchanged. Native execution requires
a real DOLFINx installation with Basix, UFL, MPI and PETSc; the tests below
were run using DOLFINx 0.9.0 and PETSc 3.22.5. There is no solver substitute.

## Declared capabilities

| Configuration | Supported in this typed workflow |
|---|---|
| Geometry | Connected, full-dimensional 2/3-D first-degree mesh geometry; axis-aligned rectangles and bricks or caller-owned native DOLFINx mesh + named exterior facet tags |
| Cells / solution space | Triangles/tetrahedra and quadrilaterals/hexahedra; continuous Lagrange solution degree 1 or 2 |
| Scalar equations | Steady Poisson, heat conduction, diffusion-reaction and transient heat/diffusion-reaction (backward Euler) |
| Material | Positive scalar conductivity, spatially affine positive scalar conductivity or constant symmetric positive-definite tensor; positive capacity; nonnegative reaction |
| Scalar forcing and BCs | Numeric or polynomial spatial/time data for source, Dirichlet, Neumann flux, Robin exchange, initial condition; explicit time step/count |
| Solid mechanics | Small-strain static isotropic 2-D plane stress/plane strain and 3-D elasticity; Young's modulus, Poisson ratio, spatial polynomial full-vector displacement/traction and body force |
| PETSc | Direct LU; iterative CG/Jacobi or GMRES/ILU with tolerances and iteration count; error on nonconvergence |
| Results | Primary DOF data with physical coordinates, topology, named components, units, time, configuration, mesh fingerprint and solver convergence diagnostics; optional derived diffusive flux or stress at native DG0 cell interpolation points (not volume averages), plus UPD PhysicalSample export |

Only the combinations actually tested in the manufactured benchmarks are
numerically verified here; this is not experimental validation, a production
qualification or a guarantee that every possible combination is well posed.
No legacy FEniCS substitution, disconnected domains, distributed MPI output,
nonlinear materials, contact, large-deformation or dynamic structural mechanics,
arbitrary coupled PDE forms, curved high-order geometry, or adaptive mesh/time
stepping is implied. Trusted user-owned UFL variational callbacks for other
physics can use the existing `external_solvers.generic_contract.FEniCSxAdapter`;
this API deliberately does not accept executable code or expression strings.

## Example 1: steady thermal slab with convection

The form is `-div(K grad(u)) + reaction*u = source`.
A prescribed Neumann value is the outward co-normal **n·K grad(u)**, not the
outward physical diffusive flux **-n·K grad(u)**. Robin is
`n·K grad(u) + h*u = h*ambient` with positive transfer coefficient.
Unspecified named exterior sides carry homogeneous natural data; the result
records those groups explicitly.

```python
from pinneapple_simulation.external_solvers.fenics import (
    AffineConductivity, FenicsBoxMesh, FenicsLinearOptions, FenicsScalarBoundary,
    FenicsScalarProblem, solve_native,
)

config = FenicsScalarProblem(
    mesh=FenicsBoxMesh(bounds=((0., 1.), (0., 1.)), subdivisions=(24, 12)),
    boundaries=(
        FenicsScalarBoundary("x-", "dirichlet", 1.),
        FenicsScalarBoundary("x+", "robin", 3., transfer=2.),
    ),
    conductivity=AffineConductivity(1., (1., 0.)),  # k(x)=1+x
    source=-1.,  # manufactured exact solution T=1+x
    field_name="T", field_units="K", flux_units="W/m^2",
    options=FenicsLinearOptions(degree=1, method="gmres", rtol=1e-10,
                                include_cell_fields=True),
)
result = solve_native(config)
sample = result.to_physical_sample()  # xarray data on node and cell axes
print(result.coordinates.shape, result.values.shape, result.diagnostics)
```

Supply consistent physical units and coordinates in metres. Scalar units and
flux units are metadata declarations; the API does not perform unit conversion.
Anisotropic conductivity may instead be a symmetric positive-definite
`((2., .25), (.25, 3.))` tensor. A spatially affine scalar conductivity is
checked for positivity throughout the bounding box of the first-degree mesh.

## Example 2: transient configuration

The time-dependent equation is
`capacity * du/dt - div(K grad(u)) + reaction*u = source`.
Polynomial terms specify coefficient, one nonnegative integer power per axis
and optionally the time power. This is data, not an evaluated Python string.
The configured initial value must match all essential BCs at time zero.

```python
from pinneapple_simulation.external_solvers.fenics import (
    FenicsBoxMesh, FenicsScalarBoundary, FenicsScalarProblem, FenicsTimeGrid,
    PolynomialTerm, ScalarPolynomial, solve_native,
)

source = ScalarPolynomial((PolynomialTerm(2., (0, 0)), PolynomialTerm(2., (1, 0))))
left = ScalarPolynomial((PolynomialTerm(1., (0, 0), time_power=1),))
right = ScalarPolynomial((PolynomialTerm(2., (0, 0), time_power=1),))
transient = FenicsScalarProblem(
    FenicsBoxMesh(subdivisions=(12, 8)),
    boundaries=(FenicsScalarBoundary("x-", "dirichlet", left),
                FenicsScalarBoundary("x+", "dirichlet", right)),
    source=source, capacity=2., time=FenicsTimeGrid(dt=.05, steps=10, initial=0.),
    field_name="T", field_units="K",
)
history = solve_native(transient)
assert history.values.shape[0] == 11  # includes initial t=0 frame
```

## Example 3: static solid mechanics

```python
from pinneapple_simulation.external_solvers.fenics import (
    FenicsBoxMesh, FenicsElasticBoundary, FenicsElasticityProblem,
    FenicsLinearOptions, solve_native,
)

solid = FenicsElasticityProblem(
    mesh=FenicsBoxMesh(bounds=((0., 1.), (0., .2), (0., .2)), subdivisions=(8, 3, 3)),
    boundaries=(FenicsElasticBoundary("x-", "displacement", (0., 0., 0.)),
                FenicsElasticBoundary("x+", "traction", (1000., 0., 0.))),
    young_modulus=210e9, poisson_ratio=.3, mode="solid_3d",
    options=FenicsLinearOptions(degree=2, include_cell_fields=True),
)
displacement = solve_native(solid)
# displacement.values: (1, n_dof_nodes, 3), ux,uy,uz in metres
# displacement.cell_values: native DG0 stress components, Pa, at separate cell coordinates
```

Set `mode="plane_stress"` or `"plane_strain"` on 2-D meshes;
the constitutive laws are intentionally distinct. Optional cell stress
components in 2-D are the in-plane tensor components (not the out-of-plane
plane-strain normal stress). Specify full vector essential constraints sufficient
to suppress rigid body modes. Body force is per volume in N/m³; traction is
stress in Pa. No displacement-gradient conversion or assumed tractions.

## Native tagged mesh interoperability and parameter sweeps

For a native DOLFINx mesh imported from a user's Gmsh/XDMF workflow, pass
`FenicsTaggedMesh(mesh, facet_tags, {"inlet": 1, "outlet": 2, "walls": 3})`
as the problem's mesh. Facet tags must belong to that mesh, partition its entire
exterior, and contain only explicitly named unique positive tag IDs. Interior
tags, missing sides and conflicting constraints at meeting DOFs are rejected.
Mesh importing remains owned by the native caller; no solver scripts are run.

Use standard dataclass replacement to sweep settings (e.g.
`dataclasses.replace(config, conductivity=k)` for a constant conductivity),
keeping provenance with each result. Unsupported inputs and native failures
raise rather than returning partially populated or fabricated data.
Static fields use one time index (0); transient histories include the initial
value and one index per step. `result.connectivity` uses actual native
Lagrange DOF ordering; P2 connectivity is higher-order, not a linear VTK cell.
Cell-derived values and primary nodal fields have separate coordinate and
sampling axes in the exported PhysicalSample.

## Reproduce numerical verification

With DOLFINx available in the current PINNeAPPle Python interpreter:

```bash
python -m pytest -q tests/pinneapple_simulation/test_fenics_native.py \
  tests/pinneapple_solvers/test_fenics_reference_adapter.py \
  tests/test_fenics_workflow.py tests/test_solve_compare_experiment.py
python examples/fenics_native_configurable.py
```

Backend tests explicitly skip when DOLFINx is unavailable, while data contract
tests still run. The manufactured examples check analytic values, mesh
refinement, anisotropic/spatial conductivity, the Neumann sign convention,
Robin exchange, transient forcing and initial data, nonzero-Poisson-ratio
constitutive laws, optional cell data and native tagged mesh extraction.
