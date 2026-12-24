# Parameterized and native OpenFOAM cases

This opt-in API complements the focused rectangular-duct reference and the
existing OpenFOAM case lifecycle. It does **not** replace the legacy
OpenFOAMRunConfig or translate arbitrary PDEs automatically. Install a
compatible OpenFOAM distribution separately and source its environment
before importing and executing cases. Verified with OpenFOAM.com v1912
(patch 200626), serial execution.

## Typed box generator

Use the same typed configuration for parameter studies. The orthogonal
hexahedral mesh has arbitrary finite SI origin, positive lengths, independent
cell counts and grading; designate one empty axis with a single cell for
2D. All six patches have stable names: xmin/xmax/ymin/ymax/zmin/zmax.
Every active patch must have an explicit boundary condition.

    from pinneapple_simulation.external_solvers.openfoam import (
        BoundaryValue, BoxMesh, BoxNumerics, HeatBox, run_openfoam_box,
    )

    mesh = BoxMesh((1, .5, .1), (18, 4, 1),
                   origin=(2, 3, 0), grading=(1.5, 1, 1), empty_axis="z")
    thermal = {
        "xmin": BoundaryValue("fixedValue", 300.0),
        "xmax": BoundaryValue("fixedValue", 350.0),
        "ymin": BoundaryValue("zeroGradient"),
        "ymax": BoundaryValue("zeroGradient"),
    }
    model = HeatBox(mesh, BoxNumerics(10, .1, 50), .2,
                    thermal, initial_temperature=300)
    result = run_openfoam_box(model, sample_times="all")
    sample = result.to_upd(field_units={"T": "K"})

Temperature T is in K, thermal diffusivity DT is m²/s (not thermal
conductivity). The generated heat case uses native laplacianFoam and
transient Euler discretization; fixed value, fixed scalar gradient
and insulated/zero-gradient conditions are available.

For incompressible laminar Newtonian flow, use LaminarFlowBox with
kinematic viscosity in m²/s, independent initial U and p, and per-patch
velocity/kinematic pressure boundary conditions. The generated patch
contract is fixed U/zeroGradient p or zeroGradient U/fixed p; walls
have fixed U (including moving no-slip walls). For prescribed pressure
values, p is in m²/s², **not Pa**. The user may select:

* simpleFoam (stationary SIMPLE; demands explicit native convergence)
* icoFoam (transient PISO)
* pimpleFoam (transient PIMPLE, configurable outer correctors)

The numerical controls include time step, end time/iteration limit,
write cadence, linear/residual tolerances, nonorthogonal and pressure
correctors, upwind/linear/linearUpwind convection schemes, and SIMPLE
relaxation factors. The typed box generator is laminar only; turbulence,
other boundary-condition families, multiphase and buoyancy are native
case configurations described below, not claimed as generated presets.

Example: change viscosity, lid velocity, mesh and solver independently.

    from pinneapple_simulation.external_solvers.openfoam import LaminarFlowBox

    mesh = BoxMesh((1, 1, .1), (12, 12, 1), empty_axis="z",
                   wall_patches=("xmin", "xmax", "ymin", "ymax"))
    U = {name: BoundaryValue("fixedValue", (0, 0, 0))
         for name in mesh.active_patches}
    U["ymax"] = BoundaryValue("fixedValue", (.15, 0, 0))
    p = {name: BoundaryValue("zeroGradient") for name in mesh.active_patches}
    cavity = LaminarFlowBox(mesh, BoxNumerics(.2, .01, 10),
                            .015, U, p, solver="pimpleFoam")
    flow = run_openfoam_box(cavity, sample_times="all")

To retain input dictionaries without running them, write_openfoam_box
writes to a new or empty directory. No existing input is modified by
run_openfoam_box.

## Trusted, prepared native cases

For CAD/mesh and settings beyond the box generator, build the audited native
OpenFOAM case using the tools appropriate to that solver and version.
The adapter copies only 0/, constant/ and system/ into a fresh directory,
leaving the source unchanged.

    from pinneapple_simulation.external_solvers.openfoam import (
        NativeField, NativeOpenFOAMConfig, run_native_openfoam,
    )

    config = NativeOpenFOAMConfig(
        solver="simpleFoam",
        fields=(NativeField("U", 3, (0, 1, -1, 0, 0, 0, 0)),
                NativeField("p", 1, (0, 2, -2, 0, 0, 0, 0))),
        end_time=500,
        termination="steady",
        mesh="existing",
        timeout_s=120,
    )
    # Requires a trusted local case, with application simpleFoam,
    # startFrom startTime, startTime 0, stopAt endTime, endTime 500.
    result = run_native_openfoam("my_prepared_case", config, trusted_case=True)

Choose existing mesh, blockMesh, or blockMesh + snappyHexMesh; checkMesh
must report Mesh OK before solving. The cell-count cap is checked after
mesh generation/import, not a general resource sandbox. Prepared native
case allowlist includes simpleFoam, icoFoam, laplacianFoam, pimpleFoam,
scalarTransportFoam, buoyantBoussinesqSimpleFoam,
buoyantBoussinesqPimpleFoam and interFoam. The last three application
families and snappyHexMesh path are **not validated in the present
test selection**. Additional turbulence/multiphase/material models
remain controlled by the audited native dictionaries; there is no
blanket verification claim. This adapter does not execute custom
shell hooks. Includes, dynamic-code/common runtime-library directives,
symlinks, restarts, MPI and moving/multiregion mesh are out of scope.
This is not a sandbox: never pass an unaudited downloaded case or
untrusted binaries.

## Output and evidence

Fields are finite scalar, vector, symmetric tensor or tensor volume
fields, in shape (n_times, n_cells, n_components) and actual native
cell order. Single uniform field values are expanded only to the
confirmed mesh cell count. Native dimensions are validated/retained
as the seven SI exponents. ASCII and native little-endian 32-bit-label,
64-bit-scalar binary fields/mesh are supported. No gzip.
Static planar polyhedral cell centres and volumes are computed from
oriented polygon/tetrahedral integration in actual owner/neighbour order;
warped faces, open/degenerate cells and mismatched counts fail rather than
using an approximate bounding box. The exact integration was checked on
an independently specified translated skew tetrahedron and actual box meshes.
The v1912 postProcess writeCellCentres function failed with a native sha1
IOstream error on the test installation, so this route does not depend on it.

Result provenance records input, mesh and output SHA-256 hashes, backend
build and completion type. Logs stay accessible in memory. SIMPLE output
times are pseudo-times, not physical seconds; an end-time transient
status is completion, not steady convergence. The adapter refuses a
SIMPLE run that reaches its time limit without native convergence.
to_upd returns one cell-centred PhysicalSample (the existing PINNeAPPle
training interchange); no interpolation, volume-to-node conversion,
unverified time averaging or experimental validation is implied. Named
units annotate native values, never apply unit conversion.

### Measured native v1912 evidence

These are scoped numerical/integration verifications, not experimental
validation. All runs completed using actual installed executables.

| Case | Setup | Evidence |
|---|---|---|
| Thermal diffusion | 12×4×1; alpha=.1; uniform; heated ends; t=10 s | max error 0.002722 K against linear steady limit |
| Thermal diffusion | 18×4×1; alpha=.2; graded; t=10 s | max error 7.295e-7 K against linear steady limit |
| Mixed thermal BC | 16×4×1; Dirichlet 300 K, gradient 10 K/m, t=40 s | max error 2.546e-7 K against linear steady limit |
| icoFoam cavity | 12×12×1; nu=.01, lid .1 m/s; t=.1,.2 s | final max Ux=.032391 m/s |
| pimpleFoam cavity | same mesh, nu=.015, lid .15 m/s, two outer correctors | final max Ux=.061632 m/s at .2 s |
| simpleFoam cavity | same mesh, nu=.01, lid .1 m/s | SIMPLE converged in 61 iterations; Ux range -0.019315 to 0.073882 m/s |
| Pressure driven 3D | 18×6×6; nu=.02; fixed pressure drop .04 m²/s² | SIMPLE converged in 237 iterations, mean Ux=.005727 m/s |
| Prepared scalarTransportFoam | 24×4×1; prescribed U=.1 m/s; alpha=.2; t=15 s | max error 0.006834 K against 1D advection-diffusion steady limit |
| Prepared existing mesh | heat diffusion, native binary format | finite output, correct cell count and volume; original input unchanged |

The actual tests in tests/pinneapple_simulation/test_openfoam_generic.py
also enforce no fallback on incomplete steady convergence.
