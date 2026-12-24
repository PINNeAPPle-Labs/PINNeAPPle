# Native multi-region conjugate heat transfer

The OpenFOAM native CHT interface extends the static single-region adapter,
reusing its trusted staging, native command lifecycle, strict mesh/field
reader, SI exponents, and PhysicalSample result. Separate fluid and solid
regions retain their individual actual-order meshes, cell-centred data,
native time snapshots and source hashes. No translation of arbitrary PDEs,
implicit interpolation or synthetic replacement fields is performed.

## Parameterized concentric countercurrent exchanger

The existing PINNeAPPle process-components planner and concentric geometry,
initial condition and thermo case generator can now be executed directly.
Use audited, finite positive SI material properties and laminar stream
conditions within the candidate generator's supported range.

    from pinneapple_systems.process_components.cht_case_spec import plan_concentric_cht
    from pinneapple_simulation.external_solvers.openfoam import run_concentric_cht

    hot = dict(mass_flow=.003, density=998, viscosity=.001,
               cp=4180, thermal_k=.6, temperature_k=323.15)
    cold = dict(mass_flow=.006, density=998, viscosity=.001,
                cp=4180, thermal_k=.6, temperature_k=293.15)
    plan = plan_concentric_cht((.01, .012, .025), .08,
                               hot, cold, 16., 12, 8)
    result = run_concentric_cht(plan, end_time=60, delta_t=.2,
                                solid_density=8000, solid_cp=500,
                                quadrant_cells=2, radial_cells=(2,1,2))
    print(result.diagnostics["patches"])
    print(result.diagnostics["transient_sensible_budget"])
    sample = result.native.regions["wall"].to_upd(field_units={"T":"K"})

This preserves the original candidate's directions (countercurrent hot
and cold), regions, explicit mapped walls, material models and mesh
design. All generated native inputs are SHA-256 hashed. The wrapper
retains written snapshots and increases write precision so continuity
and heat diagnostics are not dominated by output rounding. A physical
field pressure here is thermodynamic pressure in Pa, not the kinematic
pressure used by incompressible single-region simpleFoam.

## Trusted prepared multi-region heat exchangers

For other civilian thermal geometries/material configurations, prepare a
native OpenFOAM directory. The transient CHT runner accepts explicit
named fluid/solid regions, pre-existing split planar meshes or a
blockMesh cell-zone model to split, plus each region's desired volume
and optional ASCII boundary scalar fields.

    from pinneapple_simulation.external_solvers.openfoam import (
        MultiRegionCHTConfig, NativeField, RegionRequest, ScalarPatchRequest,
        run_native_cht,
    )
    t = NativeField("T", 1, (0,0,0,1,0,0,0))
    u = NativeField("U", 3, (0,1,-1,0,0,0,0))
    native_phi = ScalarPatchRequest("phi","hotInlet","surfaceScalarField",
                                    (1,0,-1,0,0,0,0))
    config = MultiRegionCHTConfig((
        RegionRequest("hot","fluid",(t,u),(native_phi,)),
        RegionRequest("cold","fluid",(t,u)),
        RegionRequest("wall","solid",(t,)),
    ), end_time=60, mesh="existing", sample_times="all")
    result = run_native_cht("local_prepared_case", config, trusted_case=True)

The explicit requested names/kinds must equal the literal regionProperties
list. Every region must have a verified static mesh (checkMesh reports Mesh OK).
The region graph must be connected through reciprocal conformal mappedWall
patches, including at least one fluid-solid interface. The runner checks
actual face geometry alignment, positive matching areas and configured
native coupled temperature type, T neighbour field and proper kappaMethod.
Only conformal planar mapped faces are supported; arbitrary nonconformal,
moving/multi-phase interfaces, multi-region turbulence closures beyond the
verified candidate, parallel runs and steady chtMultiRegionSimpleFoam are
not qualified by this work. Output field selection is explicit: missing
or nonfinite fields, dimensions, component counts, bad interfaces or
unwritten final time fail rather than returning partial data.

The source is copied into a fresh working directory and left unchanged.
The caller must trust/audit the case as for the single-region native adapter:
this is **not** a security sandbox for arbitrary uploaded OpenFOAM files.
No shell hooks are accepted. The explicit boundary scalar parser reads
ASCII native volume/surface scalar types with declared dimensional
exponents. It uses a stored boundary value if present; only when a
volume scalar patch explicitly has zeroGradient may it recover the
owner-cell value. No velocity-to-mass-flux conversion is performed.
"all" returns all retained native positive output times, not unwritten
time steps. Each region has a separate PhysicalSample conversion.

## Actual verification with OpenFOAM.com v1912

The following measured example is a coarse educational/industrial-style
countercurrent fluid-solid-fluid exchanger. It is **not** a design
qualification or measurement of a manufactured heat exchanger. The
original generator targets v2312, but this exact case executed without a
thermophysical dictionary substitution using native v1912 chtMultiRegionFoam.
All three native mesh checks passed. 528 total cells: hot 240, cold 192,
wall 96. Two conformal coupled interfaces, each containing 96 faces.
The 60 s transient saved ten snapshots (6 s spacing).

Final native results (mass-weighted temperature, area-weighted pressure):

| Quantity | Hot | Cold |
|---|---:|---:|
| Inlet mass flow [kg/s] | 0.002700949 | 0.005401898 |
| Outlet mass flow [kg/s] | 0.002700949 | 0.005401898 |
| Inlet temperature [K] | 323.150000 | 293.150000 |
| Outlet temperature [K] | 321.422928 | 293.998745 |
| Static pressure drop [Pa] | 0.105293 | 0.017687 |
| Sensible loss/gain [W] | 19.498587 (loss) | 19.164606 (gain) |
| Mass relative imbalance | 1.974e-10 | 3.227e-11 |

The measured mass rates differ from the planner's analytic circular-area
target 0.003/0.006 kg/s because the coarse native polygon cross-section
areas are smaller. This error is not hidden; use mesh refinement before
interpreting design flow rates. Maximum temperature differences between
reciprocally mapped final face values were 5.20e-8 K (hot-wall) and
2.83e-9 K (cold-wall).

Transient window 54–60 s: hot/cold/wall sensible storage rate was
0.082874 / 0.089459 / 0.222854 W, total 0.395187 W. Net sensible advective
input estimated by trapezoid over the end snapshots was 0.409225 W,
difference 0.014039 W. This is a **partial constant-property sensible
budget**, not full native energy-equation closure. End-wall conduction,
pressure and kinetic work terms were not extracted, and there is no
independent interface heat-flux balance. A transient completion does not
assert steady state: steady heat duty and steady energy imbalance fields
remain unset. No experimental, mesh-converged, turbulent or full-plant
validation is claimed.

Tests: tests/pinneapple_simulation/test_openfoam_native_cht.py validates
native completion and full region extraction, mass and sensible budget
evidence, conformal temperature continuity, existing-region mesh source
immutability, and rejection of wrong thermal coupling. Native tests skip
only when the required executables are absent.
