# Native solver industrial starter cases

A small, executable catalog of **scoped civilian engineering subproblems** using
the PINNeAPPle native adapters. These examples do not claim to simulate an
entire installation, to be coupled multiphysics models, or to reproduce
measurements from a plant or field. They deliberately expose physical inputs
and mesh controls, execute the actual solver, save the returned fields, and
include independent verification where a closed-form solution exists.

## Setup and run

These examples require the native adapter changes for CalculiX, OpenFOAM,
FEniCS/DOLFINx and OPM Flow. Install the source checkout that contains them;
they are not part of older published wheels. Install each native engine
according to the corresponding adapter's documentation and check its availability.
This was exercised with OpenFOAM v1912, CalculiX 2.20, DOLFINx 0.9.0/PETSc
3.22.5, and OPM Flow 2024.10, using Python 3.13.5 and NumPy. No external
solver is substituted if missing or failed.

From the repository root:

```shell
python examples/industrial_solver_cases/run.py --list
python examples/industrial_solver_cases/run.py --case heat_exchanger --out runs/hx
python examples/industrial_solver_cases/run.py --case drill_pipe --out runs/pipe
python examples/industrial_solver_cases/run.py --case furnace_wall --out runs/wall
python examples/industrial_solver_cases/run.py --case oil_reservoir --out runs/res
```

Use a **new** output directory per run; the script will not silently overwrite
or accept stale artifacts. The actual numerical arrays are saved as
`fields.npz` with explicit units in the names, mesh/location arrays and
time axes where applicable. The `summary.json` records actual results, input
configuration and backend provenance. Native CalculiX and OPM artifacts remain
in the run directory. OpenFOAM's in-memory result is saved via the generated
fields and hash metadata; no hidden simulation is invoked. Input parameters
are JSON overrides of the listed typed defaults:

```shell
python examples/industrial_solver_cases/run.py --case heat_exchanger \
    --params '{"pressure_drop_pa":25,"wall_thickness_m":0.04,"hot_film_w_m2_k":1000}' \
    --out runs/hx_variant
python examples/industrial_solver_cases/run.py --case drill_pipe \
    --params '{"axial_force_n":50000,"outer_radius_m":0.065,"sectors":16}' \
    --out runs/pipe_variant
python examples/industrial_solver_cases/run.py --case furnace_wall \
    --params '{"conductivity_w_m_k":4,"hot_bulk_k":1200,"duration_s":7200}' \
    --out runs/wall_variant
python examples/industrial_solver_cases/run.py --case oil_reservoir \
    --params '{"cells_x":6,"lower_perm_md":20,"upper_perm_md":90,"injection_rate_m3_day":5,"duration_days":6}' \
    --out runs/res_variant
```

All parameters are validated before execution, and unknown parameter names
are rejected rather than silently ignored. Native engine errors propagate;
the absence of a summary is not success.

## What can actually be run

| Sector / case | Solver and scoped physics | Configurable inputs and results | Important missing physics for the full equipment |
|---|---|---|---|
| Heat exchanger | OpenFOAM steady laminar passage and independent FEniCS separating-wall conduction with two Robin boundaries | Length, gap, width, pressure difference, density, kinematic viscosity, mesh; wall thickness, conductivity, bulk fluid temperatures and film coefficients; cell-centred velocity/kinematic pressure and nodal wall temperature | Both fluid streams, thermal advection, tube bundles, supports, multiphase/boiling, turbulence, conjugate coupling, fouling, thermally induced stress. The two native solves are **not coupled**. Assign film coefficients independently from evidence; the CFD solve does not derive them. |
| Drilling / drillstring | CalculiX linear static elasticity of a meshed annular, unthreaded pipe segment under axial tension | Inner/outer radii, length, Young's modulus, Poisson ratio, axial load, radial/angular/axial divisions; nodal displacement and stress, native deck/FRD | Borehole/casing interaction, fluid pressure, torque, rotating vibration, joints/contact, fatigue/plasticity, cuttings/mud hydraulics, formation mechanics and well-control decisions. This is a structural component, not a drill-operation or pressure-control model. |
| Blast furnace | DOLFINx transient solid conduction through a homogeneous refractory wall with prescribed bulk temperature and heat-transfer boundaries; separate steady analytic comparator | Wall dimensions, material conductivity and volumetric heat capacity, Robin coefficients, boundary temperatures, initial temperature, duration/sampling and mesh; time sequence, steady field, flux comparator | Countercurrent burden flow, chemical reduction/combustion, multi-material phase change, actual cooling pipes and radiation, stress and lining erosion. This is a wall thermal problem, not a reacting shaft or process setpoint model. |
| Petroleum reservoir | OPM Flow fully active layered Cartesian dead-oil/water waterflood, two two-layer wells | Grid length/cell width/depth, independent layer permeability, vertical permeability, porosity, initial pressure/saturation, injection rate and producer BHP, three whole-day reports; pressure and water/oil saturation at native cells | Real geology, corner-point grid, faults, PVT fitting, history matching, field economics, well completion hardware and operational decisions. The default reservoir is synthetic, not SPE10 or a measured field. |

The broader APIs support their own declared capabilities. For equipment
geometries/configurations beyond this starter catalog, prepare trusted
solver-native mesh/cases using the existing OpenFOAM/CalculiX/OPM adapters,
or named-facet DOLFINx meshes with the FEniCS typed interface. For a multi-region,
multiphase, reacting, radiating or coupled solve, a validated case-generation,
boundary, material and result-field contract is still required; do not label
uncoupled simulations as conjugate/multiphysics. Use consistent physical units
and do mesh/time refinement and problem-specific verification before
engineering deployment.

Existing PINNeAPPle modules remain relevant: the effectiveness-NTU
`pinneapple_systems.process_components.heat_exchanger` is a reduced-order
system comparator (not CHT); `pinneapple_systems.digital_twin.library.blast_furnace`
is the separate steady 0D stoichiometric balance; the drill-pipe examples in
`examples/use_cases/solid_mechanics` and oilfield workflows are not replaced
by this catalog. Generic passive thermal management of civilian equipment can
reuse the wall-conduction case with appropriate boundaries, provided no
unwarranted performance claim is made for an entire system.

## Executed reference checks (synthetic cases, not plant data)

The default case runs on the native engines returned:

- Exchanger: volume-weighted mean streamwise velocity **0.00572744 m/s**,
  wall analytic thermal flux 8275.86 W/m² and max nodal temperature error
  1.19e-11 K against a one-dimensional series-resistance solution. This is a
  wall-conduction check, **not** a CHT or CFD profile accuracy claim.
- Drill pipe: polygonal annulus area 0.00442581 m², 80 kN axial force;
  average axial end displacement 3.44301e-5 m, relative error 1.35e-7
  against FL/(EA) using the *meshed polygonal area*.
- Furnace wall: 313.35–1168.72 K after 3600 s; steady analytic max error
  7.73e-12 K. The analytic check is for the steady counterpart, not the
  transient at arbitrary times.
- Reservoir: report days 2,4,7; final pressure 19.326–21.579 MPa, water
  saturation 0.1994–0.2703. Native data coverage, finite values, phase bounds,
  and closure of oil+water saturation are checked, not a grid-convergence
  or independent reservoir-solver comparison.

The regression suite tests parameter refusal, the annular deck geometry/load
sum, no stale directory reuse, and both default and parameter-variant
native runs for all four cases:

```shell
python -m pytest -q tests/pinneapple_simulation/test_industrial_solver_cases.py
```

When engines are available, the native smoke/regression cases must execute.
Missing optional solvers are explicitly skipped by the tests, never
simulated by a different engine. Validate each real application against
independent evidence and actual operating/material data before deployment.
