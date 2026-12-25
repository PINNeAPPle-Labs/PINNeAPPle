# Industrial native solver → Large Physics Model → VeriPhysics

This is a reproducible **research campaign**, not a production certification.
It composes the public PINNeAPPle LPM APIs with the native industrial adapters:

1. Define a geometry and operating-condition design space with
   `pp.lpm.problem`, explicit bounds, field names/units and fixed physical
   scales. The native sampler draws different bodies and multiple operating
   conditions for each body.
2. Generate each actual case geometry/mesh, execute the compatible native
   solver, verify its own output contract and archive numerical arrays,
   native artifacts, configuration and provenance. Return
   `pp.lpm.case(spec, points=..., normals=..., query=..., target=...)`, with
   actual solver target values at native query locations. No synthetic target
   fallback and no solver substitution.
3. Generate the native dataset once with `pp.lpm.generate_dataset` and verify
   one-to-one case/geometry/condition lineage and dataset file hashes.
4. Train `pp.lpm.fit(dataset=...)` using a **predeclared** architecture,
   hyperparameters, and a geometry-disjoint training/validation/locked test
   partition. A body never appears in two partitions at different operating
   conditions. Only training groups fit the model; validation calibrates the
   native OOD signature. The locked partition is evaluated once and is not
   consulted for model/hyperparameter selection.
5. Restore the saved model with `pp.lpm.predict` for each locked case. Store
   its predicted mean, ensemble spread and reference target, in physical
   units, and model OOD flag. The model card, native accuracy/boundary/
   conservation/residual gates and train-only constant field baseline are
   retained.
6. **Required VeriPhysics stage on every successful fit.** Use the native
   `pinneapple_veriphysics.surrogate_gates.relative_l2` and
   `SurrogateGateResult` to evaluate each physical field on every locked
   design separately, declared research error thresholds, universal field
   domains (absolute temperature and pressure positive; water saturation
   in [0,1]; kinetic energy density, von Mises equivalent stress and equivalent plastic strain nonnegative), and native OOD flags.
   Also report field RMSE, training-only mean baseline, and a dimensionless
   aggregate using the problem's fixed field scales. These checks do not
   invent BCs or conservation, or equate finite field data to a PDE residual.
   The native physical/gate and surrogate verdicts remain separate.

**Fail-closed verdict:** REJECT if any applicable required check (including
native validation gates or locked OOD) fails. Otherwise REVIEW: independent
physical/experimental verification and UQ calibration remain incomplete.
Unasked or unavailable checks are explicitly `not run`. No automatic
production APPROVE exists. Solver success, aggregate accuracy, or passing a
sign/range check does not independently verify a surrogate.

## Supported scoped problems and model selection

| Case ID | Native calculation and training target | Recommended LPM | What is *not* trained/claimed |
|---|---|---|---|
| `exchanger_cht` | OpenFOAM `chtMultiRegionFoam` in a parameterized concentric-tube demonstrator; temperature at actual hot/cold fluid and separating solid cell centres | Attention geometry-conditioned point operator | No full commercial exchanger geometry, boiling/fouling, or industrial validation. Field output is temperature only; velocity/pressure don't exist on solid cells. |
| `refractory_recession_life` | PINNeAPPle radial moving finite volumes with conservative material/enthalpy loss; mapped temperature and global recession | Attention | Axisymmetric uniform wear, illustrative kinetics and cycles; no service-life, local hot spot or safety prediction. |
| `steel_continuous_casting` | PINNeAPPle 3-D conservative transient enthalpy FV; temperature and liquid fraction on native hexahedra | Attention | Straight filled billet, plug advection and three film cooling zones; no coupled fluid flow or plant calibration. |
| `iron_reduction_shaft` | PINNeAPPle axial FV, solid-bound oxygen and H₂/H₂O/CO/CO₂/N₂ species plus separate gas/solid temperatures; cylindrical envelope only | Attention | Lumped transient DRI/BF shaft slice; no full BF, chemistry equilibrium, process calibration or 3-D fields. |
| `furnace_wall` | DOLFINx transient refractory slab heat conduction; temperature on native 3-D FEM nodes at explicit duration, geometry and boundary/material inputs | Attention | No reacting furnace shaft, burden motion, chemistry, cooling pipes, or measured lining properties. |
| `drill_pipe` | CalculiX annular drill-pipe component under axial load; native nodal displacements and axial stress | Attention | No pressure control, contact/thread geometry, rotating drillstring, formation, mud flow or drilling dynamics. |
| `automotive_impact` | CalculiX explicit elastic test coupon impact against a fixed barrier; native nodal mechanical outputs at declared terminal snapshot | Attention | Not a full vehicle, occupant/safety system, crush plasticity, damage or safety prediction. Kinetic energy density derives from native velocity, not an analytical label. |
| `oil_reservoir` | OPM Flow heterogeneous orthogonal oil/water synthetic waterflood; pressure and water saturation at native cell centres at final report time | Attention | No field-calibrated reservoir, black-oil dissolution/vaporization, corner-point geometry, history matching or field development decision. |
| `civil_hull_panel` | CalculiX static linear-elastic civilian hull plating panel under hydrostatic service pressure; three displacement components and von Mises equivalent stress at actual native matched nodes | Attention | Not a complete vessel, vessel resistance, sea-state loading, fatigue, plastic buckling, collision or naval certification. Small-deflection screen required. |
| `elastoplastic_coupon` | CalculiX implicit nonlinear dynamic controlled compression and free force unloading of a synthetic hardening material coupon; final native axial displacement and equivalent plastic strain | Attention | Material-characterization component only; no contact impact, fracture, crushing, measured material calibration or vehicle safety prediction. |

The native point operator is a deliberate first choice: all seven families
have physical-location queries, changing geometry and nonuniform
finite-volume/finite-element samples; they do not silently reshape these
fields onto a common regular grid or require surface-only queries. Use the
actual native LPM architecture instead of inventing an FNO mesh adapter.
`mlp` is a simpler baseline architecture and `geotokens` an optional
alternate geometry-token architecture. For larger structured grids an
independently verified FNO workflow may be suitable, but this catalog does
not claim its support. Model choice must be made using a predeclared
validation protocol and a new independent locked dataset for final
confirmation, not by repeatedly measuring an already viewed locked test.
The selected backbone is recorded in every card.

Civilian passive thermal equipment simulations can reuse the appropriate
heat-transfer family with reviewed physical boundary conditions, never
substituting a generic slab for an entire equipment/system validation.

## Repository checkout and native engines

The example modules are source-checkout examples, not an installed-wheel
entry point yet. They depend on the separately reviewed native expansions
and industrial starters/CHT/elastic-impact adapters: #3780, #3782, #3783,
#3784, #3785, #3786 and #3787. Optional `civil_hull_panel` and
`elastoplastic_coupon` further require #3788 and #3789 respectively (both
remain separately reviewed dependencies of this registry extension). Use a checkout containing these dependencies
before trying to run. Do not merge the example-only branch ahead of the
required solver changes. Keep repository root on `PYTHONPATH` (for the
existing drill-pipe helper) and install PINNeAPPle or add `src`:

```shell
export PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH"
python -m examples.industrial_lpm.run --list
```

Use compatible actual native tools (verified target environment:
OpenFOAM v1912, DOLFINx 0.9.0/PETSc 3.22.5, CalculiX 2.20, OPM Flow
2024.10). No installation is performed by the examples, and absent/native
failed solver raises an explicit exception. Keep output directories outside
the source tree and use a **fresh** directory each time. DOLFINx JIT requires a
writable cache; use a writable `XDG_CACHE_HOME` in isolated environments.

## Commands

A small CPU execution smoke: six geometries × two operating conditions =
12 independent native solver runs per problem, 20 epochs, no claimed
accuracy or large-data scale. Three geometry groups train, one validates
and two are locked (the exact IDs are saved). Execute different problem
campaigns separately.

```shell
python -m examples.industrial_lpm.run --case exchanger_cht --out runs/lpm_exchanger
python -m examples.industrial_lpm.run --case furnace_wall --out runs/lpm_furnace
python -m examples.industrial_lpm.run --case drill_pipe --out runs/lpm_pipe
python -m examples.industrial_lpm.run --case automotive_impact --out runs/lpm_impact
python -m examples.industrial_lpm.run --case oil_reservoir --out runs/lpm_reservoir
python -m examples.industrial_lpm.run --case civil_hull_panel --out runs/lpm_ship
python -m examples.industrial_lpm.run --case elastoplastic_coupon --out runs/lpm_elastoplastic
```

A larger **predeclared independent campaign** (native simulation cost grows
with the product of geometries × conditions; profile resources before
increasing it). Do not tune based on an observed locked error:

```shell
python -m examples.industrial_lpm.run --case oil_reservoir \
  --geometries 24 --conditions 2 --epochs 200 --width 32 \
  --seed 1042 --device cpu --out runs/lpm_reservoir_independent
```

For expensive cases select `--generate-only` to stop after a verified native
dataset, without pretending that any model was trained or verified. The
native `pp.lpm.fit(dataset=...)` can later consume that immutable dataset;
the automatic industrial evidence stage is part of the CLI full fit route.
Do not conflate a standalone library fit with the complete industrial
verification pipeline. The CLI also exposes `--architecture`,
`--holdout-fraction`, `--locked-fraction`, `--ensemble-heads`,
`--batch-designs`, `--width`, `--lr`, `--device`, and `--seed`.
Invalid split settings are refused before simulation.

For a completed campaign, recompute the **saved-prediction** evidence only,
without rerunning simulations, changing predictions, training/tuning or
altering the native card:

```shell
python -m examples.industrial_lpm.run --verify-run runs/lpm_reservoir
```

This verifies saved target arrays against the native dataset hashes, uses
original locked OOD flags (unknown if absent), and writes a renewed
supplemental report and adjacent evidence pointer. It is not a new locked
test or a model-selection operation.

## Outputs

- `configuration.json`: immutable-at-start campaign parameters, field
  scales, reference and design-space bounds.
- `native/custom-*/`: case-level actual generated/native geometry, solver
  output and provenance (individual native outputs may be compact archives).
- `native_manifest.json`: one entry per native case, including geometry
  and operating parameter identity, artifact byte counts and SHA-256.
- `dataset/manifest.json` and `dataset/designs/*.npz`: native LPM normalized
  dataset, including geometry gate, source metadata and hashes.
- `dataset_audit.json` and `split_audit.json`: completeness, immutable
  dataset identity and explicit geometry IDs by partition.
- `model/model.pt`, `model/card.json`, `model/view.json`, `summary.json`:
  existing PINNeAPPle native trained checkpoint, card, visualisation data,
  metrics and trust statuses.
- `locked_predictions/custom-*.npz`: actual query positions, solver label,
  restored mean, ensemble standard deviation in each field's physical
  units; `industrial_summary.json` records OOD and locked evidence paths.
- `locked_veriphysics.json`: required field-granular native VeriPhysics
  checks, universal physical domain checks, saved OOD status, native card
  gates, predeclared-scale aggregate, train-only baseline, missing checks
  and REJECT/REVIEW verdict. Thermal envelope and CHT regional metrics are
  also saved where the native queries support them. Never rely just on mixed-unit raw L2 (e.g.
  petroleum pressure in Pa can dominate saturation). `model/industrial_veriphysics.json`
  is a separate evidence link with SHA-256; native card remains immutable.
- `pipeline_status.json`: state/stage, verification decision and production
  approval always false. If a solver fails, the pipeline records the failed
  stage, preserves already-produced native case artifacts, exits with the
  actual error and does not train on an incomplete dataset.

The native card and the supplemental checks deliberately **do not assert**
experimental or production validity. Ensemble spread is not a calibrated
prediction interval. Models that fail research tolerances or baselines are
still valuable negative results; preserve them for reproducibility. A larger
fresh-seed campaign is distinct evidence, not a replacement for an observed
locked failure.

The original five industrial case families each have a small smoke (60
successful native designs in total) and five
predeclared independent larger campaigns (240 successful native designs)
were measured. These are CPU research tests, not production LPMs or
industrial experimental validation. All expanded campaigns remained REJECT
after field-level, engineering-envelope, OOD and incomplete-physics evidence.
The furnace expanded campaign initially refused an inadequate coarse tetrahedral
reference and was restarted with a uniform refined Q1 grid **before training**;
the failed attempt and native source snapshot remain evidence.

For example, the executed 48-native-case OPM independent campaign improved
the locked aggregate relative L2 to 3.304% versus 4.100% constant mean,
but fieldwise pressure 3.304% and water-saturation 16.666% relative L2
show that the aggregate hides unacceptable saturation accuracy. Both
predicted fields met universal domain bounds, some locked cases were
flagged OOD, and conservation/boundary/PDE and independent/UQ validation
were not established: the verdict remains REJECT. This is a synthetic
numerical study, never a field-reservoir accuracy claim. The expanded CHT model achieved 1.638% overall temperature
relative L2 (hot 1.525%, wall 1.367%, cold 1.916%) but 31.72% of locked queries
violated its declared inlet envelope ±1 K. The expanded refractory model
achieved 6.265% L2 but 7.92% of locked rows violated its thermal envelope ±2 K.
The native references met those respective envelope checks. Preserve these
failures as research results without clipping predictions or changing gates
after inspection.

The optional civilian hull-panel campaign completed a 12-native-case smoke
and an independent 48-native-case campaign (24 fresh geometries, seed 2027,
200 predeclared epochs). The expanded model's dimensionless combined locked
error was 23.156% versus 83.050% train-only constant mean baseline (raw mixed
unit aggregate 20.722% vs 66.507%); displacements and von Mises require
separate assessment. All 48 checked native force-balance indicators passed
(max relative imbalance 3.1234e-6). However, the surrogate remains REJECT; all 12 expanded locked cases
failed the nonnegative von Mises field-domain check (native labels remained
nonnegative). Static solver verification does not prove predicted displacement/stress
accuracy, hull compliance, or vessel-scale performance.

The elastoplastic coupon smoke completed 12 native simulations (six geometries
× two operating conditions), 20 epochs, all native numerical screens passed.
Raw locked error 15.37% vs 4.93% constant baseline (dimensionless combined
30.68% vs 30.10%); model REJECT. Equivalent plastic strain remained
nonnegative on the four locked designs, which is insufficient for approval. Equivalent
plastic strain nonnegativity and von Mises nonnegativity are mandatory common
VeriPhysics field-domain checks when those fields are present, not optional
manual scripts. A sign check is not a yield-surface, hardening, plastic
dissipation or full structural-equilibrium proof; absent physics operators
remain not run and require independent validation.

## Tests

```shell
python -m pytest -q tests/pinneapple_simulation/test_industrial_lpm_runner.py \
    tests/pinneapple_simulation/test_industrial_lpm_optional.py
```

The lightweight orchestrator suite uses an **analytical test fixture only**
to test parameter refusal, geometry split leakage, absent provenance,
native failure propagation, actual LPM fit/reload, tampered target
refusal, OOD unknown/failed gates and fail-closed verification. Separate
real-engine campaigns exercise the original five and two optional callback families; no
fixture is used as an engineering dataset. Model/simulation errors and
uncomputed physical checks must remain visible.

## Required native-data 3-D visualization

After locked prediction and VeriPhysics, every successful full campaign now
renders `visualization/` (Matplotlib is needed; Blender is not required).
A render failure is recorded separately and the campaign cannot claim the
complete stage. The existing numerical model and verification remain available.

- `interactive.html`: genuinely offline, self-contained Canvas 3-D view. Open
  the downloaded file in a modern browser; drag any panel to synchronize the
  camera, scroll to zoom, select any physical field, toggle mesh context.
- `field-00.png`, etc.: studio-style isometric plates for **every** predicted
  field, native solver / restored surrogate / signed error side by side. Shared
  native/prediction color scale and symmetric signed error scale in physical
  units. All points are the exact native query coordinates, not estimated
  fields between samples. `render_status.json` identifies the default PNG.
- `native_query_fields.ply`: ASCII point-cloud export (metres, native primary
  field RGB and native/predicted/error scalars) for Blender or mesh viewers.
  Some viewers import only positions/colors, not custom scalar properties.
- `render_status.json`: selected locked design, source SHA256s, mesh source,
  field ranges/units/errors, render artifact SHA256s, explicit VeriPhysics
  verdict and `production_approved: false`.

The default example is the lexicographically first locked test case, not the
best-scoring result. Explicitly select a different locked label if needed:

```sh
python -m examples.industrial_lpm.run --render-run /path/to/completed-run
python -m examples.industrial_lpm.run --render-run /path/to/completed-run --render-label custom-0000008
```

Rerendering verifies the saved locked target/coordinates and VeriPhysics report
hash and does not rerun a native solver, refit, or alter model weights. It
replaces the visual artifacts in the run's visualization folder. CCX native C3D8
and C3D8I deck topology, native DOLFINx cell connectivity and the archived OPM
rectilinear grid axes supply actual wireframe mesh context. The CHT archive
contains cell centers and exact surface samples but no native face/vertex
connectivity; it is explicitly shown as points, without reconstructed topology.
For all cases, plotted values remain point samples in undeformed physical
coordinates (no false interpolation or deformed-surface claims). The images
are native-data visual evidence, not Blender photorealistic model reconstructions
or experimental/plant validation. No render changes the VeriPhysics verdict.

For genuine Blender Workbench rather than the default studio-style raster,
install Blender 4.x on `PATH` and add `--blender` to either command. This
optional stage calls Blender in background, rendering the selected primary
field as actual 3-D sample glyphs with archived mesh edges, and writes
`scene.blend`, `blender.png`, `blender_scene.json`, and `blender.log`. The
editable scene embeds all glyph geometry/materials and uses an orthographic
camera; it is not a smooth interpolated simulation or CAD reconstruction.
The default field in the scene matches `render_status.json`. If Blender is
missing or rendering fails, the requested Blender stage reports failure and
preserves the already completed offline outputs; it never fabricates a render.


## Advanced industrial domain geometry (separate research families)

The original seven families remain unchanged and their old results **cannot**
be treated as evidence for the new geometries. Run `--list` to discover the
following additional candidates. These use actual conforming volume geometry
rather than illustrative CAD or enlarged point sprites. Every successful
native run saves `geometry.npz` (vertices, hex topology, boundary quad faces,
oriented triangulated surface and owner cells, physical cell volumes) and
`surface.obj` as the actual undeformed domain boundary in metres. The
visualization stage reads the hashed mesh edges; it does not interpolate
cell-centre fields onto the surface.

| New case | Physical geometry and source | Status/limitations |
|---|---|---|
| `oil_reservoir_corner_point` | 12×8×5 corner-point grid, sloping undulating strata, anisotropic channel and five-layer contrast, four partial-completion wells, 60-day waterflood. Actual OPM EGRID COORD/ZCORN/ACTNUM checked, pressure METRIC bar→Pa, restart fields in declared i-fastest order. | A native OPM Flow 2024.10 midpoint run was observed (480 cells, pressure 21.147–25.848 MPa, Sw .1924–.5490). Synthetic, not history-matched; no inactive cells/fault offsets. |
| `furnace_lining` | Full annular profiled refractory solid with hearth, bosh, belly, stack and throat; 32 sectors × 8 radial × 25 axial = 6400 hex, exterior facet tags. Native DOLFINx/PETSc Robin transient conduction. | Geometry checked. Native solve not yet established. No reacting burden, gas, radiation, cooling system, multi-material brick interfaces or process coupling. |
| `drill_tool_joint` | Actual hollow pipe with tapered upset tool-joint transitions on both ends, mesh conforming through bore and transition, axial force. | Geometry checked; first native run failed on CCX coordinate input formatting, corrected deck serialization awaits rerun. No threads, torsion, rotation, formation or tool joint contact. |
| `civil_stiffened_hull_panel` | Curved clamped civilian hull plating bay with three integrated thickened rib bands and actual hydrostatic traction. | A native CalculiX 2.20 midpoint run was observed (672 hex, 1131 nodes, equilibrium residual 8.996e-7, max displacement 4.739 µm) using the prior serialization. No whole vessel, actual weld details, fatigue, damage or certification. |

The initial native numerical output directories were lost when the temporary
execution environment reset. The midpoint measurements above are observed
execution results, not archived reproducibility evidence. The source was
reconstructed from its written implementation and must be rerun on a fresh
environment; no LPM training on these new variants or production approval
is asserted. Three additional separately named advanced geometry candidates have been added; native execution and training for them remain unverified after the reset. No numerical fields are fabricated if their native solver or admission checks fail.

Start with native dataset generation, which checks actual solver field
admission and manifest hashes, rather than treating geometry-only results
as training labels:

```sh
python -m examples.industrial_lpm.run --case oil_reservoir_corner_point --out /fresh/reservoir --generate-only
python -m examples.industrial_lpm.run --case furnace_lining --out /fresh/lining --generate-only
python -m examples.industrial_lpm.run --case drill_tool_joint --out /fresh/tool-joint --generate-only
python -m examples.industrial_lpm.run --case civil_stiffened_hull_panel --out /fresh/panel --generate-only
```

Omit `--generate-only` for a complete geometry-disjoint training, mandatory
VeriPhysics and visualization lifecycle when the required native solver is
installed and the generation succeeds. These are research candidates and
may fail physical or numerical checks. Geometry checks are not a proof of
numerical convergence, independent physical validation or production safety.


### Three further advanced variants (native execution pending)

| Candidate | Actual native-domain redesign | Explicit scope |
|---|---|---|
| `exchanger_double_pipe_refined` | Longer double-pipe countercurrent multi-region case, 0.45–0.65 m length, 32 circumferential/32 axial stations; 13,312 generated native cells. Checks actual regional polyMesh hashes, solver cell ordering and temperature envelope; archives native case inputs, fields, mesh and extracted patch surfaces. | No fictional shell-and-tube headers/manifold. Low-Re single-phase CHT, no field validation. |
| `automotive_crash_box` | Nonprismatic hollow tapered rectangular crash-box, 640 conforming hex cells, fixed separate barrier, explicit dynamics and contact surface selection from real mesh. Native energy and impulse screens, actual matched FRD node/cell IDs. | Guided low-speed elastic component impact only; transverse motion constrained, no irreversible folding, damage, whole vehicle or crash safety certification. |
| `elastoplastic_profiled_coupon` | Solid dogbone-style coupon, reduced rectangular gauge, tapered shoulders, 224 hex cells. CalculiX nonlinear quasi-static displacement compression and free unloading; checks measured tip displacement, residual force and PE. | No uniform-bar analytic work comparison for variable section. No calibrated material model, fracture, standard qualification or production approval. |

The reconstructed seven generators were executed after a second reattachment using NumPy and minimal exact prerequisite geometry sources. All six conforming volume geometry/OBJ exports and the CHT blockMesh dictionary generation completed; all computed cell volumes were positive. The tapered crash-box quadrature mass/volume ratio was 0.9999999999999994. This is a fresh geometry/input-only verification; native solver execution and full pytest suite remain pending. Values above denote generated/planned mesh counts, not completed simulations. Do not use their
outputs operationally before independent numerical verification. In particular,
use the documented solver and prerequisites without fallback.


Fresh geometry-only evidence (midpoint parameters, six actual volumes, CHT generated
input dictionaries; no physics fields): reservoir 702 nodes / 480 hex / 784 surface
triangles; furnace 7488 / 6400 / 4224; drill 1280 / 864 / 1536; curved hull 1131 /
672 / 1664; crash box 1008 / 640 / 1408; profiled coupon 435 / 224 / 704. CHT
13,312 planned native finite-volume cells. The separately delivered generated
geometry/input archive contains 50 members with verified SHA256s (archive SHA256
`dd7d7f67a321757532af6541def8682f764f657facc591b0771e0902ca91a9f4`).

## Whole civilian vehicles and stationary aerospace ground storage

Three further case families preserve the earlier panel, component and thermal
cases rather than overwriting their evidence. Each uses the same fail-closed
generation, native provenance, geometry-disjoint fit, locked inference, ensemble
spread, VeriPhysics and visualization stages.

| Case | Actual modeled domain | Native scope |
|---|---|---|
| `civil_full_ship` | Entire parametric dry-cargo hull, stem/transom, main deck, double bottom, bulkheads, central girder and aft deckhouse, all in a connected volume mesh. | Supported static linear elastic CalculiX hull with prescribed hydrostatic pressure, gravity and deck loading. Not a free-floating vessel, hydrodynamics, detailed weld or maritime class assessment. |
| `automotive_full_car_impact` | Complete passenger car equivalent body, hood/trunk, roof, side skins, shaped wheel wells, floor, rails and transverse webs. Separate wheel OBJ is display-only and excluded from the numerical model. | Controlled low-speed elastic early-contact snapshot with fixed barrier; no complete rebound or crash duration claim. No vehicle safety rating, calibrated sheet-metal crush/fracture or occupant model. Native energy, momentum and contact admission must pass before any labels are used. |
| `civil_aerospace_ground_storage` | Inert stationary civilian cargo storage jacket, conforming annular insulating volume; non-flight ground infrastructure only. | CalculiX DC3D8 steady conduction, prescribed inner and outer temperatures, insulated ends, independent logarithmic annulus solution and thermal envelope. No flight article, launch, propulsion or trajectory. |

Example commands (requires the supporting native CalculiX adapter PRs and a
working `ccx` executable; choose new output paths):

```sh
python -m examples.industrial_lpm.run --case civil_full_ship --out /fresh/full-ship --geometries 6 --conditions 2 --epochs 40 --blender
python -m examples.industrial_lpm.run --case automotive_full_car_impact --out /fresh/full-car --geometries 6 --conditions 1 --epochs 40 --blender
python -m examples.industrial_lpm.run --case civil_aerospace_ground_storage --out /fresh/ground-storage --geometries 6 --conditions 2 --epochs 80 --blender
```

For the first case the native solver uses prescribed supports, not a simulated
ocean. The second is an equivalent compliant elastic body and should not be
interpreted as a realistic crashworthiness result. Run `--generate-only`
first for expensive cases: an incomplete native campaign is a failure, not
permission to fit from partial/fabricated fields. On the thermal case the
locked report additionally checks the exact annular reference, normalized by
the imposed temperature difference rather than absolute temperature.

The model checkpoints and reports preserve their actual verdicts; the
research fixtures are not production qualification. The earlier native
component/thermal/reservoir demonstrations and their rejection decisions
remain independent.

### Native admission fixes exercised during the whole-vehicle expansion

The profiled drill-tool joint now has a fresh twelve-case native campaign
and an actual trained checkpoint (not the earlier failed-input attempt).
For the profiled elastoplastic coupon, abrupt release of the compression
displacement caused the native static solver to cut back and reject the
step. The revised solve first measures the exact compressive nodal reactions,
replays that same compression, switches the measured reactions to equivalent
external loads, and ramps those forces to zero. It checks the replay at the
peak and the measured free residual displacement and force.

Native nodal extrapolation can make equivalent plastic strain negative near
a yield front. Rather than clipping those results, archive the extrapolated
nodal values for diagnosis and obtain actual native PEEQ at every C3D8
integration point through DAT output. Validate completeness, time alignment,
nonnegativity and accumulation, then report the arithmetic integration-point
mean at each cell with the native displacement interpolated at its center.
This is a cell-level target, not nodal PEEQ or a volume-weighted integral.

## Planned higher-budget LPM training (all 32 registered case families)

The six-geometry smoke run tests wiring only. For a future research campaign
choose an explicit profile **before** generating any data; `research` and
`large` differ in native design budget, latent width/depth, epochs, and
ensemble members. They are runnable proposed budgets, **not high-fidelity
solver or trained-model quality claims**.

| Refined case | Research geometries × conditions | Native design count |
|---|---:|---:|
| `exchanger_double_pipe_refined` | 192 × 6 | 1,152 |
| `furnace_lining` | 192 × 6 | 1,152 |
| `iron_reduction_shaft` | 128 × 5 | 640 |
| `steel_continuous_casting` | 160 × 6 | 960 |
| `refractory_recession_life` | 128 × 6 | 768 |
| `drill_tool_joint` | 192 × 5 | 960 |
| `oil_reservoir_corner_point` | 256 × 6 | 1,536 |
| `civil_stiffened_hull_panel` | 192 × 5 | 960 |
| `automotive_crash_box` | 128 × 4 | 512 |
| `elastoplastic_profiled_coupon` | 192 × 5 | 960 |
| `civil_full_ship` | 128 × 5 | 640 |
| `automotive_full_car_impact` | 128 × 4 | 512 |
| `civil_aerospace_ground_storage` | 128 × 5 | 640 |

`research`: 300 epochs, width 64, latent width 32, two attention layers,
eight ensemble members. `large`: four times as many independent geometries,
two additional operating points per geometry, 600 epochs, width 128, latent
width 64, three attention layers, twelve ensemble members. Both predeclare
~70% training / ~15% validation / ~15% locked geometry groups; all operating
conditions for a geometry stay in the same partition. The exact counts,
required solver and independent verification gaps are printed before running.

```sh
# Read-only: print exact config, counts, scope and verification needs.
python -m examples.industrial_lpm.run --case oil_reservoir_corner_point --profile research --plan

# Full campaign on an appropriately provisioned environment.
python -m examples.industrial_lpm.run --case furnace_lining --profile research --device cuda --out /fresh/furnace-study --blender

# Separate expensive native generation from later training, WITHOUT regenerating.
# The GPU/device choice is part of the predeclared configuration.
python -m examples.industrial_lpm.run --case civil_full_ship --profile research --device cuda --out /fresh/ship-study --generate-only --blender
python -m examples.industrial_lpm.run --fit-existing /fresh/ship-study
```

The staged fit only accepts a completed generate-only run: it verifies the
configuration and native manifest hashes, all native evidence and dataset
files, and unchanged problem declaration; it rejects a previously fitted
campaign or incomplete/failed native campaign. It never calls the native solver
again or changes model architecture, training budget, or locked partition after
generation. It does not resume interrupted *native* generation: retain the raw
failed-case diagnostics, correct the issue, and declare/restart a new campaign
or explicitly recover only byte-verified native decks and output with admission
rerun.

Train-only baseline, validation-only calibration/selection, locked accuracy,
physical domains, OOD and independent physical gates remain mandatory.
Increase budgets only after verifying native numerical resolution and
case-point stability; for each family the plan describes the additional
mesh/time-step, conservation, material, boundary, and independent experiment
work needed. Ensemble spread is **not calibrated UQ**; no profile bypasses
REJECT or automatically approves production. A larger run can still fail.

## Reactive iron reduction shaft — new axial finite-volume reference

The standalone API is available as `pp.metallurgy` or directly via
`pinneapple_simulation.metallurgy`.

```python
import pinneapple as pp
cfg = pp.metallurgy.ShaftConfig()
ref = pp.metallurgy.solve_reduction_shaft(cfg)
print(ref.diagnostics())
# Shapes: time × axial finite-volume cells × native state channels
print(ref.state.shape, ref.gas_temperature_k.shape, ref.oxygen_removal_fraction.shape)
```

This is a **civil iron direct-reduction shaft and solid-phase blast-furnace
shaft slice**, not a complete blast furnace or metallization predictor.
The cylinder is a constant-area domain; gas enters at the bottom and solids
enter at the top. The gas initial composition is the inlet composition but
the initial temperature of both phases is the solid feed temperature.
Gas and solid advect in opposite directions, with imposed bulk phase
throughput and outflow by upwind flux. Each cell evolves five gas species,
solid Fe and bound oxygen, and separate gas/solid sensible enthalpy
densities. Lumped reactions H₂ + O(bound) → H₂O and CO + O(bound) → CO₂
conserve atoms. Effective Arrhenius rate parameters, product-inhibition
factor, constant heat capacities, volumetric phase heat exchange and
reaction enthalpies are explicit research inputs; they are **illustrative,
not experimentally determined pellet parameters**. The model does not
enforce thermochemical equilibrium or distinguish successive iron oxide phases.

The finite-volume transport records integrated inlet/outlet fluxes for
all conserved species and phase sensible enthalpy. The energy ledger adds
chemical enthalpy offsets of water and CO₂ relative to their reactants,
consistent with the input effective reaction enthalpies, and records these
at the boundaries as well as in the domain. Interphase heat exchange is
equal and opposite; the local reaction source is applied to the solid.
This closure is a check of the stated simplified model, not a rigorous
real-system enthalpy-of-formation calculation. Temperatures outside the
declared 250–1800 K research domain, invalid input fractions and failed
ledger closure fail closed rather than fabricate or clip labels. The native
result retains the actual state and cumulative flux/reaction arrays, not
just a scalar output.

The short default simulation is **startup**, not steady-state reduction.
The default 750 s run is 12.5% of nominal solid residence time (6000 s);
its reductant/solid-bound oxygen inlet molar-flux ratio is approximately 0.272.
The solver reports both residence times and this ratio, which are informative
scope checks, not prescriptions. The fraction of feed-bound oxygen removed
is not metallization in a multistage iron ore process. Missing physics
include pressure drop, gas compressibility, pellet diffusion, burden
permeability, multiphase thermochemical equilibrium, carbon deposition,
radiation/wall losses, coke/raceway/slag and melting. Published shaft
model context: [Detailed Modeling of the Direct Reduction of Iron Ore in a
Shaft Furnace (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6213245/);
this implementation does not reproduce that more detailed model.
A higher-fidelity multi-phase alternative would require a separately
implemented and validated simulator, e.g. [NETL MFiX](https://mfix.netl.doe.gov/doc/mfix/26.1/html/index.html).
Neither MFiX nor Cantera runtime is integrated/tested by this contribution.

```sh
python -m examples.industrial_lpm.run --case iron_reduction_shaft --profile research --plan
python -m examples.industrial_lpm.run --case iron_reduction_shaft --profile research --device cuda --out /fresh/shaft-study --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/shaft-study
```

The proposed research budget is 640 independent native designs and the
large budget is 3,584. These campaigns have not been executed.
The LPM supplies parameterized cylinder surface samples and 48 queries
at the actual axial cell centers. All eight target fields are cross-sectional
averages (not *pointwise* 3-D fields). The OBJ and surface triangle archive
represent the visual cylinder envelope; no 3-D discretization is claimed.
Native inputs, axial faces, time-history, state, fluxes, reaction extents and
invariant residuals are stored in `native_fields.npz` and `provenance.json`
with the existing audited manifest. Locked inference checks raw gas fraction
bounds and closure, oxygen removal bounds, positive temperatures and fieldwise
accuracy, and independently recalculates native reference elemental/energy
closure from hashed raw histories and boundary fluxes. None of those substitute for the surrogate's PDE conservation,
boundary and residual checks, or calibration against experiments. The existing
render pipeline displays actual axial queries over the archived cylinder
envelope; no arbitrary interpolated field or manufactured 3-D results.

A measured minimal CPU wiring smoke (six distinct geometries, one condition,
two epochs, 17,800 parameters) generated all native cases, split 3/1/2
geometry groups, saved a model/card, produced locked predictions and rendered
the native/predicted comparison. The model **failed**: scaled locked relative
L2 0.9843 versus training-mean baseline 0.0893, VeriPhysics REJECT (8 gates
passed, 30 failed). No higher-budget, calibrated or approved model is claimed.
The separate unit tests include independent elemental and energy accounting,
reaction-wise boundary balances, a source-free analytic one-step transport
check, exact local phase heat exchange, positive reaction, refinement direction
and archive alignment. They test this numerical implementation rather than
industrial suitability.

## Localized metal roll-bite reference (experimental)

 `metal_rolling_bite` exercises native CalculiX thermal DC3D8 film cooling, followed by native C3D8 finite-strain frictionless indentation against a curved work-roll segment in a symmetric octant. Temperature-dependent illustrative J2 plasticity is updated from the thermal preconditioning nodal temperatures. It is **not** a complete hot/cold rolling pass: no rotation, material feed, friction, thermomechanical feedback, plastic heating, commercial-grade constitutive calibration or plant validation. Raw thermal/mechanical fields, strip/tool meshes and deformed geometry are archived. Targets are temperature, z-displacement and normal stress interpolated at cell centres and arithmetic mean of native integration-point PEEQ. Native thermal energy and contact-force balance are independently checked on locked data; these are not surrogate PDE or experimental validation.

    python -m examples.industrial_lpm.run --case metal_rolling_bite --profile research --plan
    python -m examples.industrial_lpm.run --case metal_rolling_bite --profile smoke --out results/rolling_bite

The research profile is a planning budget, not an executed or validated campaign. Native CalculiX is required; no fabricated fallback.

## 3-D continuous steel casting: transient solidification reference

```python
import pinneapple as pp

c = pp.metallurgy.CastingConfig()
r = pp.metallurgy.solve_continuous_casting(c)
print(r.diagnostics())
# Native axes, time history, actual 3-D cell centres and phase/temperature fields.
print(r.temperature_k.shape, r.liquid_fraction.shape, r.coordinates_m.shape)
```

This standalone civil metallurgy reference extends the existing one-dimensional
`pp_casting` Stefan family rather than replacing it. The domain is a straight,
filled rectangular strand in fixed Eulerian coordinates, with prescribed
plug advection along positive z. It is not an initially empty mould model,
moving-mesh model, turbulent liquid-flow simulation or full caster including
rolls and cooling hardware. Piecewise linear specific enthalpy is
`H = cp*T + L*f_liquid(T)` with a prescribed solidus/liquidus interval.
The exact inverse of this relation gives temperature; no numerical clipping
of the output is used. The native finite-volume solver integrates advection
of total enthalpy, equal-and-opposite conductive fluxes in all three
directions, and wall fluxes. The inlet uses prescribed feed enthalpy; the
outlet uses upwind advection; both axial diffusive faces are insulated.

Four transverse walls use Robin films in mould, secondary-spray and
downstream cooling zones, with exact axial overlap of each cell face and
the corresponding zone. The half-cell conduction resistance is in series
with each effective film. All material properties, temperatures, velocity,
cooling zone boundaries and coefficients are explicit SI parameters.
Default material and film values are illustrative, not fitted to a particular
steel grade or plant. The explicit conservative CFL bound accounts for
advection, all conductive faces and side film flux; the thermal envelope is
checked before labels are admitted. Density and conductivity are constant;
there is no meniscus dynamics, fluid convection, shrinkage, deformation,
radiation as a distinct law, segregation, crack prediction or hot shell
measurement. Literature context: [3D Transient Heat Transfer Simulation and
Optimization for Initial Stage of Steel Continuous Casting Process,
ISIJ International (2023)](https://www.jstage.jst.go.jp/article/isijinternational/63/5/63_ISIJINT-2022-479/_html/-char/en).
That study has substantially richer model/measurement validation; it is not
reproduced here.

```sh
python -m examples.industrial_lpm.run --case steel_continuous_casting --profile research --plan
python -m examples.industrial_lpm.run --case steel_continuous_casting --profile research --device cuda --out /fresh/continuous-casting --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/continuous-casting
```

The campaign fixes native resolution at 8×8×20 finite volumes for a small
reference, with variable geometry, speed, initial/inlet temperature, report
time and cooling zones. The proposed research budget is 960 cases; large
budget is 5,120 cases. Both require independent resolution and experimental
validation, not achieved by increasing model size or sample count. The
geometry NPZ and OBJ contain the actual oriented hexahedral grid and
extracted exterior; the LPM predicts native cell-average temperature and
equilibrium liquid fraction at final reported time. All raw enthalpy,
temperature and phase histories, actual per-step inlet/outlet advective
power, side-temperature sums per axial face, and cooling-zone heat powers
are archived. VeriPhysics independently recomputes wall power, advection,
cumulative boundary flux, energy storage and native target alignment from
hashed evidence, not the solver's saved closure scalar. Locked predictions
also have raw fraction bounds and temperature/phase consistency gates.
The native energy identity is not experimental validation, and the
surrogate's PDE balances remain not run unless separately demonstrated.

The default reference (100 s, 1,280 cells, 200 timesteps) has temperature
range 1540.83–1810 K and equilibrium phase fraction 0–1. Total cooling-zone
heat removal is approximately 33.81, 23.05 and 1.73 MJ; normalized energy
closure is below 1e-14. These are measured numerical outputs of the
illustrative setup, not an industrial estimate or shell-thickness guarantee.


## Binary phase equilibrium and heat treatment (experimental)

`binary_phase_heat_treatment` is a conservative half-slab sensible heat FV heat-soak-cool
campaign coupled one-way with exact binary global equilibrium (convex hull of two
equal-curvature quadratic Gibbs branches) and temperature-dependent phase relaxation.
Native outputs include alpha/beta mole fractions, phase-specific B compositions, thermal
history and Gibbs energy. Absent-phase compositions are virtual constrained minimizers,
not observed phase properties. Native temperatures are cell-centre averages across width and
length; the 3-D brick envelope visualizes the FV slabs, not multidimensional heat transport.
The user can instantiate `pp.metallurgy.BinaryGibbs` with explicit coefficients and declared
temperature domain, `pp.metallurgy.HeatTreatmentConfig`, then call
`pp.metallurgy.solve_heat_treatment(config)`. These synthetic constants and kinetics do not
represent calibrated Fe-C steel CALPHAD, CCT/TTT charts or actual microstructure. pycalphad/TDB
integration remains future work; no database is bundled, no phase morphology or experimental
validation implied. Source checks local solute, sensible heat and Gibbs lower bound, not
latent-heat coupling or kinetics/material calibration.

    python -m examples.industrial_lpm.run --case binary_phase_heat_treatment --profile research --plan
    python -m examples.industrial_lpm.run --case binary_phase_heat_treatment --profile smoke --out results/phase_heat


## Receding refractory lining: coupled heat transport and material loss

```python
import pinneapple as pp

cfg = pp.metallurgy.RefractoryConfig()
result = pp.metallurgy.solve_refractory_life(cfg)
print(result.diagnostics())
print(result.temperature_k.shape, result.remaining_thickness_m[-1])
```

This is a civil steel-industry straight annular lining segment, not a full
ladle or blast furnace. Unlike the earlier synthetic hotspot/growth-law
wear twin (`examples/use_cases/refractory_wear_twin`) or fixed refractory
conduction reference (`furnace_lining`), the new reference changes the
actual inner radius of a two-layer radial finite-volume domain. It couples
a cyclic prescribed bulk bath to the working lining via a film resistance,
and a cold ambient to the fixed backing via another film. Conductances
use cylindrical logarithmic half-cell resistances. A constant-property
temperature-dependent Arrhenius corrosion velocity and a separately
parameterized abrasion velocity are summed at the hot face. Rate
parameters, temperature, cycle, thickness, conductivity, volumetric
heat capacity and density are explicit SI inputs. They are illustrative,
not determined from plant measurements or slag/dissolution chemistry.

At each step, the conductive fluxes update the old mesh, the inner
working surface recedes, and an exact annular volume-overlap average
conservatively maps the retained sensible energy onto the new working
cells. The removed working material carries the actual post-thermal-step
sensible energy from the swept hot cell. Energy conservation is audited
against hot/cold film fluxes and this removed sensible energy. The
backing is not eroded; the reference fails closed before working-layer
depletion rather than extrapolating a breached structure. A chosen
remaining-thickness fraction records the first crossing time, or records
right-censoring at the actual report horizon. Threshold and censoring
refer to this model/scenario only. The model does not compute a safe
service interval or recommend maintenance. Cyclic temperature variation
is reported as a path-variation diagnostic, not a calibrated thermal
spalling, fracture or fatigue law. No axial/circumferential nonuniform
wear, refractory microstructure, slag shear, penetration or thermo-
mechanical shell integrity is modelled. Relevant primary literature:
[A pragmatical physics-based model for predicting ladle lifetime (2024)](https://www.scielo.org.za/scielo.php?pid=S2225-62532024000300004&script=sci_arttext).
Unlike that study, there is no calibrated dissolution model or CFD-derived
shear here.

```sh
python -m examples.industrial_lpm.run --case refractory_recession_life --profile research --plan
python -m examples.industrial_lpm.run --case refractory_recession_life --profile research --device cuda --out /fresh/refractory --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/refractory
```

The 768-case research and 4,096-case large profiles are proposed training
budgets, not yet trained. The LPM receives an **initial** annular cylinder
envelope and fixed initial radial cell-centre queries. Final temperature
is a layer-index mapped native field, with actual final radial positions
archived separately; not pointwise temperature at original radii.
Uniform radial recession is a case-level scalar repeated at the radial
queries. No worn geometry or final radius enters the predictor inputs.
Both initial and final faceted envelopes export actual geometric context
but do not claim a full 3-D solver. The renderer displays mapped native and
predicted values in the initial reference frame. Native raw step history
includes actual boundary powers, surface temperature, two wear rates,
removed volume/temperature/enthalpy, cumulative energy and threshold
event or censor time. The independent audit checks all pre/post
temperatures, wall films, recession recurrence, volume overlap remap,
raw target mapping, material removal and censoring against hashed histories.
Locked VeriPhysics checks also test raw output recession bounds, spatial
uniformity, report-horizon threshold status and thermal field envelope.
No surrogate event-time prediction or PDE verification is implied.

A measured default six-hour numerical run (2,160 steps, 12 working and
6 backing control volumes) gives approximately 18.901 mm uniform recession,
121.099 mm of retained working layer, ~0.17926 m³ removed volume for
the stated 1 m-height segment and ~616.46 MJ of removed sensible energy
relative to the 0 K datum. The illustrative 119 mm threshold is not
reached; the result is right-censored at 21,600 s. Relative numerical
energy closure is below 1.1e-15. These are model outputs, not measured
industrial wear, plant service life or safety claims.


## Local sheet punch forming and springback (experimental)

`sheet_punch_springback` runs actual native CalculiX nonlinear static finite strain
C3D8I sheet / C3D8 curved tool frictionless contact. The cylindrical punch bends a
finite-width clamped sheet, then retracts completely and the sheet springs back without
an imposed residual displacement. Geometry, native reactions and deformed meshes (loaded
and released), contact pressure, integration-point PEEQ and residual nodal stress are
archived. Field targets are original element-centre displacement at each stage,
arithmetic mean of native integration-point PEEQ and nodal normal-stress centre value.
Hash-verified native force/moment balance, nonzero peak contact, positive plasticity,
tool clearance and release force are checked; these do not certify the surrogate or a press
process. Illustrative isotropic J2 material; no full die stamping, deep drawing, friction,
anisotropy, rate dependence, damage or experimental calibration. Independent small-load elastic
cantilever benchmark checks basic bending response and does not validate nonlinear stamping.

    python -m examples.industrial_lpm.run --case sheet_punch_springback --profile research --plan
    python -m examples.industrial_lpm.run --case sheet_punch_springback --profile smoke --out results/sheet_springback

## Multipass moving heat input and longitudinal sectional residual stress research

```python
import pinneapple as pp
c = pp.metallurgy.WeldingConfig()
r = pp.metallurgy.solve_multipass_welding(c)
print(r.diagnostics())
```

Independent of the earlier Rosenthal steady moving-point reference, this is
a true 3-D transient finite-volume rectangular parent-plate simulation with
two to five distinct alternating moving passes, pauses and cooldown. The
absorbed electrical power is an explicit input. Each moving Gaussian
integrates over finite-volume cells and is normalized to the stated total
absorbed power within the plate: no energy is lost unaccounted at a domain
edge. All six surfaces have Robin films including half-cell conduction
resistance. The plate is already bonded and fixed; no deposited filler
geometry/element activation, phase changes, melt pool, latent heat, or
actual microstructural HAZ model. The solver rejects temperatures outside
its declared subsolidus limit. Peak and above-threshold duration are
thermal-exposure indicators from actual stored snapshots and piecewise
linear threshold crossings, not identified metallurgical HAZ boundaries.
See [Goldak et al., A new finite element model for welding heat sources
(1984)](https://doi.org/10.1007/BF02667333) for the much richer heat-source
literature. This is a distinct normalized Gaussian, not a reproduced or
calibrated Goldak model.

After each thermal history snapshot, independent cross-sections evolve
uniaxial axial fibres using a small-strain elastic/plastic return map with
thermal expansion, linear isotropic hardening and illustrative temperature-
dependent yield. Three generalized strain modes satisfy zero axial force
and two bending moment resultants per section. This allows irreversible
axial strains and near-ambient axial residual stresses within this reduced
model. Inter-section compatibility, transverse stresses, supports,
fixture contact, metallurgical transformations, heat feedback and weld
qualification are not modelled. A final temperature within 10 K of the
ambient allows the label near-ambient **sectional** residual; other cases
report only final sectional stress at a nonambient temperature. No full
tensor residual-stress, fatigue/cracking or service safety claim.

```sh
python -m examples.industrial_lpm.run --case multipass_welding_section --profile research --plan
python -m examples.industrial_lpm.run --case multipass_welding_section --profile research --device cuda --out /fresh/welding --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/welding
```

The research (768 designs) and large (4096 designs) profiles are proposed,
not trained. Native geometry is the actual structured hexahedral 3-D heat
grid. Native cell queries predict sampled peak Kelvin, exposure above the
declared threshold, final reduced longitudinal stress, and accumulated
plastic strain. The independent native evidence audit replays the actual
thermal finite-volume updates using alternative Gaussian CDF integration,
reconstructs boundary powers, checks stored thermal history, independently
checks the plastic return recurrence and zero section resultants, and
reconstructs every target. VeriPhysics checks raw field bounds and reduced
section resultants; no full surrogate PDE verification implied.

Default measured numerical reference: 384 cells, 3,844 thermal steps and
237 mechanical updates, 59.15 kJ absorbed per pass. Peak native temperature
998.72 K, maximum sampled duration above 800 K 9.91 s, normalized energy
closure about 1.08e-15 and sectional resultants about 1.82e-16. Maximum
absolute final longitudinal sectional stress 272.11 MPa, accumulated plastic
strain .00882, final maximum temperature offset about 6.37 K. These are
illustrative numerical outcomes, not validated weld data.


## Layerwise additive thermal coupon (experimental)

`metal_layerwise_additive` runs a conservative 3-D finite-volume enthalpy model with
eventwise activation of entire prelaid layers at feed temperature and alternating moving
Gaussian scans. The Gaussian power is area-integrated over each exposed top face; the
finite-domain fraction of absorbed power is conserved without artificial renormalization.
The heat ledger explicitly tracks sensible enthalpy added by each layer, absorbed laser
energy, convective losses and sensible-plus-latent energy inventory. Historical inactive
cells store NaN temperature and zero enthalpy; only final active cell centres are LPM queries.
Targets include final/peak temperature, final/peak liquid fraction and right-endpoint
time with nonzero liquid fraction. This is a thermal model with illustrative material
properties, not calibrated LPBF, a machine recipe, melt flow, powder spreading, porosity,
cracking, stress or material qualification. The continuous selector `layer_count_code`
maps [2,3) to two deposited layers and [3,4) to three; native API accepts integer counts.
Use `pp.metallurgy.AdditiveConfig` and `pp.metallurgy.solve_layerwise_additive(config)`.
Full history, layer events and native checks are archived; 3-D scene shows final occupied
mesh, not all layers before activation.

    python -m examples.industrial_lpm.run --case metal_layerwise_additive --profile research --plan
    python -m examples.industrial_lpm.run --case metal_layerwise_additive --profile smoke --out results/additive

## Cyclic machining insert thermal/wear and synthetic monitoring

```python
import pinneapple as pp
cfg=pp.metallurgy.MachiningWearConfig()
r=pp.metallurgy.solve_machining_wear(cfg)
observations=pp.metallurgy.synthetic_observations(r,seed=2027)
available_now=pp.metallurgy.causal_prefix(observations,end_s=100.)
print(r.diagnostics())
```

Extends the earlier sliding-bar wear/ranking experiment with a cutting/idle
duty-cycle reference. A fixed homogeneous normal-depth finite-volume insert
is coupled to a lumped heat-capacity holder. Face, side and holder films
remove heat. A prescribed cutting force increases with equivalent wear;
force times relative speed is cutting power and a declared fraction enters
the insert, while other energy destinations remain outside the thermal
domain. Backward Euler conserves insert-plus-holder energy. New surface
temperature and pre-step load determine temperature-activated Archard-
equivalent wear. Cut/idle transitions are exact, with zero power/wear in
idle. A chosen threshold records crossing or right-censoring at the actual
horizon. Fixed-geometry validity is checked rather than clipping wear.
This is illustrative, not calibrated machining, coating, chip/contact
mechanics, flank geometry evolution, chatter, fracture, service life or
recommended machine settings. Literature context: [2D FEM estimate of tool
wear in turning operation (2005)](https://doi.org/10.1016/j.wear.2004.11.004);
that experimental/model-calibrated approach is not reproduced here.

Actual seeded synthetic observations are embedded insert and holder temperature,
force and power with explicit missing masks. Force/power refer to the previously
completed interval; observations are available at its end timestamp.
A masked zero is a sentinel, not a reading. A causal prefix includes only
available observations, never future observations, wear labels or threshold
outcomes. The forward LPM consumes geometry and planned conditions, **not**
sensor records, so does not claim a trained sensor diagnostic. Operating
speed/duty regime labels are archived. Geometry groups are held out by the
existing runner; separate unseen operational regimes/material/actual machine
validation is still required.

```sh
python -m examples.industrial_lpm.run --case machining_tool_wear --profile research --plan
python -m examples.industrial_lpm.run --case machining_tool_wear --profile research --device cuda --out /fresh/tool --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/tool
```

Research (768 native designs) and large (4096 designs) profiles are proposed,
not trained. The query points are actual 1-D native depth cell centres in the
box envelope, not a 3-D field nor a worn geometry. The forward target
contains final and peak insert temperature, equivalent uniform wear depth
and lumped holder temperature repeated at queries. Raw cut/idle history,
temperatures, heat/power, wear, event or censoring and separate noisy masked
sensor arrays are archived. Independent native audit reconstructs the actual
cell balances, force, power partition, temperature-dependent wear recurrence,
threshold/censor outcome, target mapping and sensor random noise/missingness
from hashed evidence. Raw output gates assess uniformity, peak/final thermal
bounds and horizon threshold status; no actual predictive service-life or
surrogate PDE verification implied.

Default measured illustrative numerical run: 260 s, 1040 steps, 10 cycles,
160 s cutting, 69.47 kJ modeled mechanical cutting energy, 12.51 kJ tool
heat, peak surface 725.66 K, 54.56 micrometers equivalent wear, model
threshold of 50 micrometers reached around 243.40 s; normalized heat
balance below 8.5e-14. No measurement, industrial safety or operating
recommendations are inferred.

## Civil virtual pulse-echo inspection (experimental)

`civil_virtual_pulse_echo` runs actual 2-D staggered pressure/particle-velocity FDTD with heterogeneous density/bulk modulus and rigid reflecting boundaries. Nine independently solved monostatic emit/receive apertures and matched homogeneous numerical reference traces form defect-associated differences, including multipath. The LPM target is physically located **sensor features** (differential peak magnitude, time of peak in the declared post-source window, and RMS), not pressure at every location, directly measured defect depth or a detection probability. The energy identity uses the time-staggered mixed kinetic term and source work reconstructed from raw aperture pressures; a centre shot field replay checks saved pressure snapshots. Independent homogeneous and planar-interface timing tests check limited travel-time behavior. This is a fluid-equivalent scalar longitudinal model, not real elastic ultrasound, true cracks/voids, shear modes, transducer calibration, attenuation, field reliability or industrial qualification. No claim of certified detectability or 3-D accuracy. Native API: `pinneapple_simulation.numerical_solvers.pulse_echo.PulseEchoConfig` and `solve_shot`.

    python -m examples.industrial_lpm.run --case civil_virtual_pulse_echo --profile research --plan
    python -m examples.industrial_lpm.run --case civil_virtual_pulse_echo --profile smoke --out results/pulse_echo

## Synthetic reservoir history matching (two-phase 2-D FV)

```python
from pinneapple_simulation.oilfield import (
    HistoryMatchConfig, simulate_history, synthetic_observations,
    split_observations, fit_history, evaluate_history,
)
import numpy as np

cfg=HistoryMatchConfig()
truth=simulate_history(cfg,np.log([1.4,5.]))
observations=synthetic_observations(truth,seed=17)
cal,hold=split_observations(observations,cfg.calibration_reports)
fit=fit_history(cfg,cal)
prediction,baseline,metrics=evaluate_history(cfg,fit["log_estimate"],cal,hold)
```

This workflow is distinct from the existing 1-D Darcy or native OPM
forward waterflood studies. The horizontal synthetic 2-D grid has a known
channel facies and fixed porosity/properties. An incompressible two-phase
TPFA pressure solution uses harmonic mobility-weighted transmissibilities,
rate-controlled injector and equal-rate producer, a producer-cell
pressure gauge, and no-flow perimeter. Conservative donor-cell Corey
fractional flow advances water saturation; the exact injection and
oil/water production volumes are accounted for. This is **oil/water, not
gas or compressible black-oil**. Rate-controlled producer-cell pressure
is merely the reference gauge, not a bottomhole/well-index simulator.
There is no gravity, capillary pressure, gas PVT, fracture or field
calibration. Two bounded unknown log parameters represent background
permeability scale (1e-12 m2 units) and known channel contrast. The
calibration channels are two cell excess pressures (bar), producer
watercut, channel saturation and flank saturation; synthetic independent
Gaussian measurement deviations are .12 bar and .015 fraction units.
Seed 17 and truth [1.4, 5] are explicit for reproducibility. The same
numerical model generates and fits truth; this inverse crime is a
development test, not evidence of real reservoir geological recovery.

Fit receives only reports 1–7, uses a truncated native solve, bounded
multistart nonlinear least squares and weighted residuals. Full
observations are rejected by the fit API. Reports 8–12 are untouched
future data under a predeclared changed rate schedule. Frozen estimate
and nominal parameters [1,1.5] are compared after fitting; no heldout
tuning. Per-channel RMSE, normalized weighted error, Jacobian singular
values/rank, local log-parameter covariance and multi-start diagnostics
are saved. The covariance is a local linearized noise approximation,
not a Bayesian posterior or calibrated predictive uncertainty. See
[Jafarpour & McLaughlin, Computational Geosciences (2008)](https://web.mit.edu/dennism/www/Publications/M52_2008_Jafarpour%26McL_CompGeosci.pdf)
for more general reservoir inverse-problem context.

```sh
python -m examples.industrial_lpm.history_match --out /fresh/history-fit
python -m examples.industrial_lpm.run --case reservoir_history_match_fv --profile research --plan
python -m examples.industrial_lpm.run --case reservoir_history_match_fv --profile research --device cuda --out /fresh/forward-fv --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/forward-fv
```

The inverse CLI writes synthetic truth, frozen fitted and nominal native
states/fluxes, observations and heldout predictions, parameter estimates,
sensitivity records, PNG histories/field plots and SHA-256 manifest.
Independent audit reconstructs phase storage, actual rate/production
windows, final targets, known facies, pressure report face fluxes and
gauge. VeriPhysics-style gates compare heldout standardized error to
a predeclared threshold and the nominal baseline; even passing yields
REVIEW, never production approval.

The separate forward LPM produces native single-layer horizontal cell
pressures as excess over the fixed gauge and water saturation from
varied geometry and permeability/injection inputs. Native fields,
report fluxes and integrated phase-production ledgers are archived.
The visual envelope is a single-layer hexahedral grid, not a vertical
3-D reservoir flow model. Locked predictions are tested for nonnegative
overpressure, producer gauge, saturation bounds and field accuracy;
independent native balance is separate from surrogate PDE consistency.
The research (768 cases) and large (4096 cases) forward training budgets
are proposed only. The inverse workflow itself uses no surrogate or
learned shortcut.

## Binary compositional displacement and thermal transport (experimental)

`binary_compositional_displacement` runs actual conservative 1-D component transport of an illustrative binary CO2/pseudo-oil system, exact bounded Rachford–Rice flash (pressure/temperature-dependent K values), phase mobility-weighted upwind flux, imposed total molar rate with iterated Darcy pressure and fixed outlet pressure, plus one-way sensible heat advection/rock exchange. Each slab stores CO2 and pseudo-oil mass and a sensible thermal ledger. Equal constant phase molar volume is a simplifying model assumption; vapor mole fraction is only a model volume fraction, not a calibrated gas saturation. Absent-phase compositions are virtual normalized incipient values. No actual EOS, miscibility or dissolution/storage, phase enthalpy, water, gravity, dispersion, capillarity, trapping, real EOR/reserves or field validation; this is **not OPM**. Native 3-D slab envelope depicts one-dimensional transverse-averaged locations. Independent source/phase/transport/thermal verification checks saved raw histories; surrogate raw phase and flash relation gates do not certify component PDE conservation. Public API: `pp.oilfield.CompositionalConfig`, `pp.oilfield.binary_flash`, `pp.oilfield.solve_compositional(config)`.

    python -m examples.industrial_lpm.run --case binary_compositional_displacement --profile research --plan
    python -m examples.industrial_lpm.run --case binary_compositional_displacement --profile smoke --out results/compositional

## Transient gas-liquid flow assurance — isothermal homogeneous reference

```python
from pinneapple_simulation.oilfield import FlowAssuranceConfig, solve_flow_assurance

cfg=FlowAssuranceConfig()
r=solve_flow_assurance(cfg)
print(r.diagnostics())
```

This is a new transient finite-volume reference beyond the existing
quasi-steady no-slip FPSO hydraulics and steady single-phase network.
A constant-area pipe has separate gas and liquid conserved partial masses
and common mixture momentum, with a shared isothermal barotropic pressure.
Ideal gas density is p/c_g² and liquid density is rho_ref+(p-p_ref)/c_l².
Pressure is the positive root of the volume closure equation
m_g/rho_g(p)+m_l/rho_l(p)=1; the mixture acoustic derivative is
evaluated at fixed transported mass fractions. Pure-phase limits give
the prescribed gas and liquid acoustic speeds. Both conserved masses
advect with the common velocity. First-order finite-volume Rusanov fluxes,
with local mixture acoustic CFL, enforce conservative propagation of
pressure and composition changes. No pressure, mass or volume fraction
is silently clipped; invalid state outside the explicit research domain
fails closed. The incline profile has ascending and descending sections;
gravity impulse and exact frozen-density quadratic Darcy-friction
substep are recorded. Inlet pressure/composition pulse and subsequent
outlet pressure pulse are applied on exact event-aligned time steps.
The boundaries are numerical reservoir ghost states prescribing pressure
and inflow composition, extrapolating velocity/outflow composition; they
are not exact characteristic conditions or calibrated facilities.

Signed actual gas/liquid mass and momentum boundary fluxes, gravity and
friction impulses, raw native histories, and split friction kinetic
dissipation are saved. The latter is only a diagnostic: because this
model is isothermal and barotropic, **no thermal, internal or total
energy balance** is solved. It does not resolve slip, liquid-film,
interfacial stress, slug flow, flow regime transition, blowdown flashing,
wax/hydrates, valve/compressor dynamics, heat loss, or real pipeline
safety. The no-slip scientific scope is significantly narrower than
[e.g. Development of a fast transient gas-liquid simulator (2013)](https://www.sciencedirect.com/science/article/pii/S0920410513000168),
which includes other closure/validation work; no replication is claimed.

```sh
python -m examples.industrial_lpm.run --case transient_gas_liquid_flowline --profile research --plan
python -m examples.industrial_lpm.run --case transient_gas_liquid_flowline --profile research --device cuda --out /fresh/flowline --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/flowline
```

The 768-case research and 4096-case large campaigns are proposed only.
The swept 3-D faceted pipe is an envelope for exact native 1-D centreline
cell positions; no 3-D CFD or spatial liquid holdup is implied. The
surrogate targets final absolute pressure, cross-section gas volume
fraction, axial mixture velocity and peak pressure sampled at the stored
report times (not an unrestricted transient maximum). For each locked
case VeriPhysics independently replays the entire native EOS, Rusanov
mass/momentum recurrence, boundary fluxes, gravity, friction and kinetic
loss diagnostic against hashed raw histories and target positions.
Raw output gates test pressure domain/peak consistency, gas-fraction
bounds and numerical velocity domain. These do not verify surrogate
PDEs, real operating limits or actual peak safety.

Default numerical reference, 48 cells and roughly 1,970 timesteps:
reported pressure 4.985–5.059 MPa, gas fraction .349–.466, shared
velocity .947–2.321 m/s; normalized gas/liquid/momentum numerical
closure about 1.0e-15, 7.9e-16 and 1.1e-15. These are measured outputs
of the illustrative model, not a design or operating recommendation.

## Layered oedometric Biot reservoir consolidation (experimental)

`layered_biot_consolidation` solves actual conservative two-layer 1-D quasi-static saturated linear Biot consolidation. Vertical total compressive load is spatially uniform; exact elimination of mechanical equilibrium gives tensile strain `(alpha*delta_p-delta_L)/M` and fluid-content increment `alpha*strain+S*delta_p`, solved by implicit conservative FV with harmonic interface Darcy transmissivity. Top drained pressure follows depletion, hold, and repressurization; bottom is sealed hydraulically and displacement-fixed. Outputs are absolute pore pressure, incremental displacement and strain, effective compression increment, linearized fluid volume-content increment and peak compaction since initial state. Actual axial cell centres represent transverse means, not a 3-D basin solution. Native histories are independently checked for force/constitutive compatibility, boundary and coupled mass balance; homogeneous Terzaghi eigenfunction and resolution limit tests check the numerical implementation. Raw surrogate local constitutive/compatibility checks are not PDE conservation. No plasticity, fractures/faults, changing geometry, gravity increments, multiphase, basin-scale subsidence, field calibration or safety qualification. Public API: `pp.oilfield.BiotConfig`, `pp.oilfield.BiotSchedule`, `pp.oilfield.solve_biot(config)`.

    python -m examples.industrial_lpm.run --case layered_biot_consolidation --profile research --plan
    python -m examples.industrial_lpm.run --case layered_biot_consolidation --profile smoke --out results/biot_consolidation

## Integrated civil pipe thermal-hydraulic, corrosion and stress-cycle reference

```python
from pinneapple_simulation.oilfield import PipeIntegrityConfig, solve_pipe_integrity
cfg=PipeIntegrityConfig()
r=solve_pipe_integrity(cfg)
print(r.diagnostics())
```

This integrates actual evolving hydraulic and thermal histories with
a local pressure-only Lamé calculation and prescribed-cycle monitoring,
rather than replacing the earlier stand-alone pipe stress, fatigue,
drill-pipe FEM or corrosion/prognostics utilities. It is a straight
single-phase civil tube reference, not a dynamically drilled well or
a qualification calculation. A weakly compressible axial FV hydraulic
storage model solves pressure with two prescribed pressure-reservoir
boundaries using laminar Poiseuille segment resistances and reference-
density face mass flux. Changing fluid volume from the current inner
radius changes the pressure storage and hydraulic transmissibility.
Laminar and linear-compressibility domain checks fail closed. There is
no momentum inertia or water-hammer simulation.

Actual signed upwind fluid sensible enthalpy transport uses that new
hydraulic mass flux. Radial multi-cell wall conduction at each axial
station and inner/outer film heat terms couple to the moving fluid;
no axial wall conduction, fluid thermal-expansion EOS, pressure work,
viscous heat or corrosion reaction heat is modeled. A temperature-
dependent illustrative corrosion recession law uses the previous fluid
temperature and a declared axial activity profile. Actual annular cell
overlap conserves retained wall sensible energy; the swept material
carries its old cell sensible enthalpy out of the modeled domain.
This is not calibrated corrosion chemistry, local pitting or fracture.
The modeled thickness threshold crossing (or right-censor at the actual
horizon) is only a user-defined research indicator, not an allowable
thickness, predicted burst/collapse or recommended intervention time.

For each section, exact closed-end thick-cylinder Lamé principal stresses
under signed internal/external pressures are evaluated at the actual
receded geometry. Thermal/axial variation of stress is not solved:
there is no thermoelastic stress, tensor compatibility between sections,
buckling, yield or geomechanical wellbore coupling. Complete prescribed
pressure cycles provide measured model hoop stress ranges and a
Miner-type sum using user-supplied reference range/cycles/exponent.
It is an illustrative cycle indicator, not rainflow for arbitrary
loading, fatigue-life, fracture, defect or a safe allowable-pressure
calculation.

```sh
python -m examples.industrial_lpm.run --case integrated_pipe_integrity --profile research --plan
python -m examples.industrial_lpm.run --case integrated_pipe_integrity --profile research --device cuda --out /fresh/pipe --generate-only
python -m examples.industrial_lpm.run --fit-existing /fresh/pipe
```

The 768-case research and 4096-case large campaigns are proposed only.
Queries are actual axial section centerline coordinates. Targets
include final fluid pressure/temperature, first radial wall cell
temperature, remaining thickness, local inner hoop pressure stress
and damage indicator. The 3-D context is an initial annular envelope;
separate final axial section envelopes retain actual final radii, not
a conforming 3-D FEM or interpolated defect geometry. Native archive
contains all actual axial mass fluxes, thermal fluxes, old/new radii,
removed enthalpy, pressure, temperature, stress and cycle histories.
The independent native verifier reconstructs cell-wise hydraulic mass,
signed upwind heat, radial wall overlap/heat recurrence, corrosion
and threshold crossing, Lamé fields and complete-cycle damage update;
VeriPhysics also checks raw modeled thermal/thickness ranges, horizon
threshold status, damage nonnegativity and pressure-only Lamé
consistency. No surrogate PDE, experimental, well safety or
service-life approval is implied.

Default measured model: 480 steps over four pressure cycles, pressure
7.202–8.828 MPa, wall temperature 304.30–358.74 K, minimum remaining
wall 11.8549 mm, maximum illustrative cycle damage index about
6.985e-5, all eight model thickness thresholds right-censored; normalized
numerical mass and sensible-energy balances below 3.6e-15 and 1.4e-14.
These values are illustrative model outputs, not industrial operating
or failure recommendations.

### Axisymmetric iron reduction refinement (research, not industrial qualification)

The new `iron_reduction_axisymmetric` case is a *separate*, backward-compatible
extension of `iron_reduction_shaft`. It resolves actual annular r-z volumes
(48 axial × 8 radial cells per campaign design), not a full 3-D furnace.
Gas moves upward and solids downward; the radial gas dispersion acts on all
five species and gas sensible energy with shared conservative faces, solid
sensible energy diffuses radially, and a solid-to-ambient effective Robin
condition records signed wall exchange. The axis and gas radial wall are
impermeable; axial faces use upwind donor inventories. No wall transfer of
species. The same local kinetics and bounded reaction extents as the legacy
1-D model are retained. All coefficients are illustrative, not fitted.

Run a four-grid and three-time-step experiment (120 s startup, no full
solid residence, no experimental validation):

```bash
python -m examples.industrial_lpm.shaft_convergence --out shaft_convergence
```

The spatial sequence uses 24×4, 48×8, 96×16, 192×32 (axial × radial)
with a shared maximum dt of 0.025 s, and the temporal sequence uses 48×8
with caps 0.1, 0.05 and 0.025 s; actual dt is additionally CFL limited.
The report compares cumulative oxygen removal, wall energy, volume-weighted
solid temperature and outlet gas temperature, and tests the zero-wall-loss
uniform radial limit against the original 1-D solver on the same grid/time
cap. Raw arrays are retained for independent replay. Numerical resolution
and conservation are not validation of material kinetics.

A reproducible mini-campaign uses geometry-disjoint splits:

```bash
python -m examples.industrial_lpm.run --case iron_reduction_axisymmetric \
  --profile smoke --out axisymmetric_model --geometries 16 --conditions 1 \
  --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729
```

For larger unexecuted budgets use `--profile research` (192 geometries ×
6 conditions) or `--profile large` (768 × 8). All query labels are annular
cell averages at volume centroid coordinates on a meridional plane, invariant
in azimuth. Native archives include annular mesh quads and volumes, state
histories, species and energy boundary ledger plus wall exchange. The
3-D display surface is decorative geometry context, not a resolved 3-D
simulation; no MFiX/Cantera execution or independent plant validation is
claimed. Locked model checks compare a training-only baseline, species
closure and native history conservation; no waiver for a model failing them.
This is a solid-state reduction slice, excluding detailed iron phase
kinetics, pellet diffusion, pressure/permeability, coke/raceway/slag,
liquid metallurgy, compressibility and industrial operating recommendations.

## Refined paired work-roll local indentation (experimental)

`metal_rolling_bite_refined` preserves legacy `metal_rolling_bite` and adds actual full-width/full-thickness strip cross-section with two opposed rounded cylindrical tool segments and half-length bite symmetry. Configurable mesh and thermal/mechanical stepping, temperature-dependent J2 strength and stiffness, thermal properties and stationary Coulomb friction (not roll rotation/feed). Native DC3D8 two-face film cooling then C3D8 quasistatic finite-strain contact; actual upper/lower reactions and pressure/shear from contact, integration-point plastic strain, thermal field and deformed mesh. Half-length upper load is multiplied by two to report symmetric full-length equivalent, not an actual mill load. The independent native energy/force/geometry/target ledger, mesh/time convergence study and larger LPM budgets do not qualify the process. Consistent-capacitance thermal FE can exhibit small early-time nodal overshoot; the numerical admission limit is 1% of the imposed thermal span, reported independently without clipping (not exact discrete maximum-principle proof). No full continuous rolling, heat generation/feedback, calibrated steel/process data or field evidence. Public example functions in `examples.industrial_lpm.rolling_refined`: `RollResolution`, `RollMaterial`, `simulate_native`, `run_convergence`.

    python -m examples.industrial_lpm.run --case metal_rolling_bite_refined --profile research --plan
    python -m examples.industrial_lpm.run --case metal_rolling_bite_refined --profile smoke --out results/paired_roll

### Refined graded 3-D continuous casting

`steel_casting_graded` preserves the prior uniform `steel_continuous_casting`
case and resolves 16×16×40=10,240 true nonuniform hexahedra (8× prior cell
count). Conservative variable-cell enthalpy FV uses centroid-distance
conductive fluxes, donor-cell plug advection and a local positivity bound.
Wall-normal spacing is graded toward each surface; transverse parabolic and
within-zone axial linear film variations are exactly averaged per segment
before half-cell resistance. A straight rectangular solidification geometry
is retained to avoid inconsistent prescribed plug flow in a tapered section.
No curved strand, spray CFD, conjugate mould cooling, turbulence, shell
deformation or grade/plant calibration is claimed. Native archives retain
all step face temperatures and outlet enthalpies and reconstruct independent
zone energy and phase law. Mesh and raw fields are real, not a cosmetic CAD.

```bash
python -m examples.industrial_lpm.graded_casting_convergence --out casting_resolution
python -m examples.industrial_lpm.run --case steel_casting_graded --profile smoke \
  --out graded_model --geometries 16 --conditions 1 --epochs 80 --width 32 \
  --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The numerical study uses 8×8×20, 16×16×40, 24×24×60 at a common dt cap
0.1 s and 16×16×40 at .4/.2/.1 s (actual CFL enforced). Solidus depth from
centerline interpolation at 20%, 60%, and outlet is a numerical indicator,
not a load-bearing shell thickness. Time/space resolution, conservation and
equilibrium phase testing are not physical plant validation. Research/large
budget plans: 192×6 and 768×8 geometries × conditions, with distinct geometries
held out; no performance claim without actual training and locked tests.

## Refined full-section latent-coupled phase treatment / optional TDB (experimental)

`binary_phase_heat_treatment_refined` preserves the earlier half-slab reference and adds a full-width/full-thickness spatial 2-D thermal plate (extruded uniform length) with four independently controlled film faces. Native conservative FV conduction and implicit local enthalpy inversion couple sensible and phenomenological latent heat to temperature-dependent phase relaxation, rather than the earlier one-way thermal treatment. Actual thermal/phase histories, binary component partition and heat inventory, independent per-cell/overall energy and kinetic checks, common-step-cap spatial and independent time refinement, and larger LPM budgets. No composition diffusion between cells, transformation strain, real morphology, calibrated steel/kinetics/latent heat or process qualification.

Optional actual pycalphad: install `pip install 'pinneapple[calphad]'`. `pp.metallurgy.binary_tdb_equilibrium(path,"AL","NI",("ALPHA","BETA"), temperatures, bulk_fraction)` reads an explicitly supplied local binary TDB (two elements plus optional vacancy) using actual pycalphad and verifies phase/component closure. Multiple vertices aggregated by phase **component amount**, absent compositions NaN. Optionally pass the result's nondecreasing `phase_table("BETA")` to `pp.metallurgy.solve_phase_plate(config, table=...)` to drive phenomenological kinetic equilibrium. The module's original synthetic AL/NI-symbol demonstration is explicitly not actual alloy parameter data. TDB phase table does not supply calibrated transformation enthalpy or nonequilibrium phase chemistry. No database download. The default LPM uses illustrative BinaryGibbs and does not depend on pycalphad.

    python -m examples.industrial_lpm.run --case binary_phase_heat_treatment_refined --profile research --plan
    python -m examples.industrial_lpm.run --case binary_phase_heat_treatment_refined --profile smoke --out results/phase_plate

### Refined refractory r-z: localized slag-line recession

`refractory_recession_rz` extends but does not replace the original uniform
`refractory_recession_life` radial case. Actual finite-volume annular
slices evolve independently over 12 axial × (12 working + 6 backing) cells.
A smooth prescribed Gaussian exposure profile increases bath temperature
and apparent chemical activity near the slag line. The stationary working/
backing interface and outer radius are retained. Radial logarithmic conduction,
axial harmonic material conduction through **exact common annular face area**
on nonmatching radial grids, and conservative enthalpy transport/removal
are independently audited. Unmatched ledges and both axial ends are insulated,
an explicit staircase approximation. No conjugate bath flow, slag chemistry,
fatigue/spall, stress or plant life is claimed.

The real final stepped surface and evolving annular r-z mesh are archived.
LPM queries use initial cell reference coordinates (no final worn geometry
leakage); the local axial recession is repeated only over a column's radial
cells. Threshold observations are right-censored by axial section, not
service-life forecasts. The native physical replay does not certify surrogate
conservation or accuracy.

```bash
python -m examples.industrial_lpm.refractory_rz_convergence --out refractory_rz_resolution
python -m examples.industrial_lpm.run --case refractory_recession_rz --profile smoke \
  --out refractory_rz_model --geometries 20 --conditions 1 --epochs 80 \
  --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The six-hour numerical study uses spatial 6×9, 12×18 and 24×36 grids
(axial × total radial cells) at 5 s cap, and 12×18 at 20/10/5 s caps,
with actual stability and wear limit enforcement. No-exposure uniform
limit is compared to the legacy radial reference. Research (192×6) and
large (768×8) geometry/condition schedules are plans rather than executed
runs. Numerical convergence, energy closure and surrogate heldout error
do not establish a measured refractory lifetime or plant calibration.


### Native three-tool sheet bending and springback (refinement)

The new case **sheet_three_tool_bending** preserves `sheet_punch_springback`
and changes the boundary condition to a full finite-width solid sheet, two
rounded lower tool supports, and upper punch. Actual C3D8I sheet elements and
C3D8 rigidly prescribed tool segments, isotropic hardening, Coulomb friction,
nonlinear static loading, punch return and separate support retraction are
executed in CalculiX. The x=0 and y=0 symmetry planes suppress rigid in-plane
modes. A weak 100 N/m vertical datum spring removes the unsupported rigid
translation; its force is recorded and must remain below 0.5% of peak punch
reaction. The unloaded field is recentered at the central section. No die
cavity, calibrated process, continuous stamping, drawability, fracture or
anisotropy is represented.

The native field parser checks geometry and hex topology, aligned stage times,
PEEQ monotonicity, actual top and bottom contact, all three tool reactions,
withdrawn tool pressure and nodal clearance, and force/moment balance including
the datum. Targets are regenerated from native arrays and audited by VeriPhysics.
The independent small-strain solid simply supported beam check is not a
nonlinear forming validation. Spatial and quasi-static load-increment convergence
must be run on the same geometry and operating parameters; contact pressure and
plastic strain are especially mesh sensitive. No model approval is implied.

    python -m examples.industrial_lpm.run --case sheet_three_tool_bending --profile research --plan
    PINNEAPPLE_CCX=/path/to/ccx python -m examples.industrial_lpm.run --case sheet_three_tool_bending --profile smoke --out results/three_tool_bending

Native geometry and actual loaded and residual sheet surface meshes are exported
for visualization. The prepared research and large LPM budgets use geometry-group
held-out validation and locked test sets, independent baseline and VeriPhysics.

The distinct `sheet_three_tool_bending_frictionless` case sets Coulomb friction
exactly to zero and removes friction from its design variables. It is a separate
physical limit and dataset, not a retry or replacement of any rejected frictional
run. Native failures must remain reported; no convergence or learning metric
from the frictionless case can be transferred to frictional conditions.

### Multipass deposited welding refinement

`multipass_welding_deposited` is a backward-compatible separate extension
of `multipass_welding_section`. The prescribed straight parent plate has
two rectangular filler-ribbon regions, progressively activated when the
moving heat source enters each axial segment. Actual final active hexahedra
are exported, together with the initial plate. Activation mass and initial
sensible enthalpy are accounted for separately from electrical heat; the
finite-domain Gaussian is integrated over currently active cells and
normalized to absorbed power. Conductive fluxes cancel across active-active
faces; each exposed active face cools by a half-cell-resistance film.
A piecewise-linear enthalpy law includes effective fusion latent heat;
thermal peak and above-threshold duration use every step, not just coarse
mechanical snapshots. Outside active material is not a simulated weld.

The reduced longitudinal section model uses temperature-dependent modulus
and yield, isotropic hardening and area-weighted axial force and two bending
moment balance. Inactive/mushy/liquid fibres carry no stress; newly solidified
fibres reset a stress-free reference, including melting between mechanical
snapshots. It is not a full displacement-compatible tensor solution or an
actual metallurgical weld prediction. Mechanical energy is not coupled back
to heat. The thermal exposure indicator is a threshold descriptor, not a
validated HAZ/microstructure or weld certification.

```bash
python -m examples.industrial_lpm.deposited_welding_convergence --out deposited_resolution
python -m examples.industrial_lpm.run --case multipass_welding_deposited --profile smoke \
  --out deposited_model --geometries 16 --conditions 1 --epochs 80 \
  --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The resolution experiment uses 12×8×(3+1), 20×12×(4+2), and
28×16×(6+3) structured envelopes (parent + filler layers) and .02s cap;
inactive cells are excluded. Separate .08/.04/.02s thermal caps and
1.5/.75/.375s active mechanical sample caps, 12/6/3s cooling caps, at the
medium mesh. Actual CFL and exact activation boundaries control time.
The 250s cooling horizon is specifically a transient-resolution study,
not a fully cooled residual stress claim. Research/large budgets are
160×6 and 640×8 geometry/conditions respectively, not accuracy guarantees.

### Graded hatch/segment additive manufacturing refinement

`metal_hatch_additive` preserves the prior whole-layer baseline. This native
civilian coupon resolves two or three alternating hatch tracks, fixed physical
segments and layer-resolved graded 3-D cells; each block activates only when its
scan begins. The laser's finite-area Gaussian integral goes to the highest active
cell in each column; previously deposited cells can receive heat under the spot
tails. New material adds explicit mass and sensible enthalpy at feed temperature.
Shared harmonic face fluxes cancel; exposed faces including active/inactive
internal interfaces have separate film losses; fixed base has its own film.
Latent inventory uses illustrative equilibrium linear mushy fraction. Archived
NaNs mean not-yet-active cells, never zero-temperature material. Activation time
is the beginning of the corresponding scan interval, and post-liquid cooling rate
is a finite-difference proxy, not solidification kinetics or microstructure.
Independent archive replay reconstructs schedule, cellwise FV rates, source, face
area, deposited mass and conserved energy. Calibration, melt flow, powder spreading,
radiation, consolidation, residual stress and industrial qualification are outside
scope. Sensitivity of peak temperature and local melt/exposure must be reported.

    python -m examples.industrial_lpm.run --case metal_hatch_additive --profile research --plan
    python -m examples.industrial_lpm.run --case metal_hatch_additive --profile smoke --out results/hatch_additive

### Refined 3-D tool insert and holder

`machining_tool_holder_3d` is a separate backward-compatible extension
of `machining_tool_wear`. The actual graded rectangular insert and wider
solid holder share a conforming seating footprint, with area-specific
contact resistance derived from the declared total seat resistance.
A localized corner heat patch is resolved by exact face overlap and receives
the prescribed fraction of cutting power. Local surface-temperature
dependent Archard-equivalent depth evolves only on that patch; area-mean
wear modifies the subsequent cutting force. New-state implicit Fourier face
fluxes cancel at the interface. The declared total holder capacity is
distributed by actual cell volume and total ambient film conductance over
the exposed holder area, including half-cell conduction resistance.
Variable per-cycle duty and prescribed load amplitude use exact transition
times. Fixed insert/holder geometry remains valid only inside the declared
research wear envelope. No chip formation, breakage, actual tool life,
machine-ready settings or calibrated wear/sensor claim.

Native outputs are actual three-dimensional cell temperature histories,
local patch wear/event maps and opposite seating fluxes. LPM targets actual
insert/holder final/peak temperatures and two repeated scalar fields: max
local equivalent wear and volume-mean holder temperature. Local wear is an
archived reference map, not a surrogate 3-D wear field. Synthetic fixed
physical sensor positions are mapped to nearest cells; observations contain
only noised thermal samples and completed interval force/power, with explicit
masks and causal time cutoffs. No sensor future information or wear enters
the forward geometry/conditions model. Independent audit reconstructs each
backward-Euler cell balance, contact, face heat, wear, events and sensor replay.

```bash
python -m examples.industrial_lpm.tool_holder_convergence --out tool_resolution
python -m examples.industrial_lpm.run --case machining_tool_holder_3d --profile smoke \
  --out tool_model --geometries 16 --conditions 1 --epochs 80 \
  --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The six-cycle numerical-resolution study uses 260, 1680 and 3472 actual
cells at .25s caps, and the middle mesh at .5/.25/.125s caps. (Actual
transition-aligned dt is logged.) An analytic uniform full-face/back-only
cooling series-resistance limit and zero-load case independently test
conservation. Research (192×6) and large (768×8) geometry/condition budgets
are planned, not executed. Numerical convergence and sensor replay do not
qualify industrial wear or life.

### Three-dimensional virtual acoustic NDT refinement

`civil_virtual_pulse_echo_3d` preserves the earlier 2-D rigid-domain starter and
adds a genuinely 3-D scalar longitudinal pressure-wave finite-volume model of a
rectangular civil coupon with an ellipsoidal impedance inclusion, rasterized on
actual cells. Harmonic face inverse density, heterogeneous bulk modulus and a
spectrally bounded centered time integration are used. Nonnegative tapered sponge
in six outer computational regions damps outgoing fields; the derivative-energy
identity is in J/s² (not acoustic or elastic strain energy). Source/receiver are
finite interior disk apertures, not a calibrated transducer or actual solid free
surface. Five virtual monostatic shots store raw defect, perfectly matched sound,
and separately speed-mismatched sound traces. The last is a synthetic false-alarm
proxy, not statistical POD, false-alarm guarantee, or field qualification.
Independent archive work is reconstructed from the actual aperture traces and
center fields are re-executed. Homogeneous investigation compares travel-time
pick with known distance/speed, axis dispersion against an analytic discrete
Neumann eigenmode, and late interior RMS with/without sponge. Mesh/time sensitivity
is required; scalar acoustic model has no shear or mode conversion, crack dynamics,
material/transducer calibration, or industrial qualification.

    python -m examples.industrial_lpm.run --case civil_virtual_pulse_echo_3d --profile research --plan
    python -m examples.industrial_lpm.run --case civil_virtual_pulse_echo_3d --profile smoke --out results/acoustic3d

### Refined layered 3D petroleum reservoir and cross-grid history matching

`reservoir_layered_history_match` preserves `reservoir_history_match_fv`
and adds actual three-dimensional heterogeneous anisotropic incompressible
water/oil Darcy finite volumes (8×5×3 by default). Smooth meandering channel,
depth-dependent vertical barrier and known porosity replace a one-row 2D
facies. Fixed physical distributed-volume injector, producer, and monitor
supports do not move with grid-cell centers; the producer-support pressure
average fixes gauge and signed excess may be negative. Paired directional
TPFA flux, upwind fractional flow, exact changed control time intervals,
separate water/oil volumes and full raw local step histories are independently
auditable. No gravity, capillarity, PVT, compressibility, wellbore model,
or field qualification is claimed.

```bash
python -m examples.industrial_lpm.layered_history_inverse --out layered_inverse --starts 2 --max-nfev 18
python -m examples.industrial_lpm.layered_history_convergence --out layered_resolution
python -m examples.industrial_lpm.run --case reservoir_layered_history_match --profile smoke \
  --out layered_model --geometries 16 --conditions 1 --epochs 80 \
  --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The inverse uses a 16×10×6 finer truth with a declared 6% smooth structural
perturbation and finer time cap, fitting 8×5×3 with unperturbed known facies.
Three bounded log permeability parameters fit only reports 1–7; frozen
forecasts use reports 8–12 under known changed controls. This reduces exact
inverse crime, not independent experimental validation. A parameter on its
bound is an explicit recovery failure even if forecasts beat nominal; local
Jacobian rank/condition and linearized covariance remain conditional,
bounded sensitivity draws are not posterior/coverage. Forecast screening
uses 2-sigma weighted RMSE and a nominal baseline; recovery diagnostics
are reported separately and do not retune the fit. Mesh study uses 120,
384 and 960 cells with .05-day caps, time study .2/.1/.05-day caps at
384 cells; actual CFL logged. A priori final quantity screens: 0.2 bar
for support pressures, .02 for saturation and watercut, 1% injected volume
for cumulative phase production; decreasing successive differences also
checked. Research/large forward budgets (192×6, 768×8) are plans.

### Layered 2D compressible binary compositional refinement

`layered_compositional_2d` preserves the equal-volume 1-D starter and introduces
actual lateral and axial finite-volume pressure-driven transport in an anisotropic
heterogeneous layered reservoir section with physical extrusion thickness. Each
cell's total component moles and sensible energy are conservative; local pressure
is inverted to satisfy fixed pore volume using explicitly illustrative P/T-dependent
Rachford–Rice K values and distinct compressible phase molar volumes. Molar vapor
fraction is therefore not vapor saturation. Signed Darcy phase-volume flux is
converted to phase molar/component transport. The open inlet has specified pressure,
temperature and mixture; the outlet has specified pressure; transverse boundaries
are closed. A scheduled pressure-increase/composition control switch is event-aligned.
Reverse flow at the open interfaces fails closed because no external return-mixture
model is declared. This is an illustrative forward forecast, not reservoir history
assimilation, real EOS or calibrated miscibility, storage, EOR or reserve prediction.
Sensible fluid/rock heat only: no pressure work, phase enthalpy, gravity, water,
capillary or geomechanical model. Independent replay reconstructs internal signed
phase fluxes, component and sensible updates, boundary rates and fixed pore
occupancy from archived accepted histories. Spatial/time and material validation
remain necessary.

    python -m examples.industrial_lpm.run --case layered_compositional_2d --profile research --plan
    python -m examples.industrial_lpm.run --case layered_compositional_2d --profile smoke --out results/layered_compositional

### Thermal variable-area gas–liquid flowline (refinement 13)

`thermal_gas_liquid_flowline` augments (does not replace) the 48-cell isothermal
starter with 96 axial finite volumes, a smooth varying diameter and curved
elevation, separate conserved gas/liquid mass, common momentum and total fluid
energy, wall capacity and ambient heat loss. The ideal/stiffened-gas mixture
assumes mechanical and thermal equilibrium; parameters are illustrative, not
calibrated PVT. Stationary area-wall momentum forcing does no energy work;
gravity work is included and friction converts kinetic energy to internal
energy without removing total energy. Wall heat is exchanged conservatively.
Events align exactly with time steps. Independent EOS/algebraic checks,
signed integrated boundary flux and separate wall/fluid storage recurrence
are archived, as are the actual 1-D mesh, swept OBJ envelope, model and
VeriPhysics evidence. The envelope is not a 3-D CFD solution. No slip, slug
prediction, flash, wax/hydrates, industrial qualification or safety claim.

Run a fixed six-resolution native study:
```bash
python -m examples.industrial_lpm.thermal_flowline_convergence out/thermal-study
python -m examples.industrial_lpm.run --case thermal_gas_liquid_flowline --profile smoke --out out/thermal-model --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Research and large profiles specify larger prospective training budgets; they
are not claims of trained model or experimental validation. Compare locked
geometry accuracy against baseline and retain failed gates.

### Two-dimensional coupled plane-strain Biot refinement

`layered_biot_2d` keeps the previous layered oedometric 1-D case and adds an actual
2-D displacement/pressure solve on conforming P1 triangles, heterogeneous layered
elasticity and permeability, finite positive storage, side rollers and vertically
fixed base, top compressive traction and localized prescribed-pressure drainage
with the remaining boundary sealed. A monolithic sparse backward Euler block
system solves mechanical equilibrium and coupled fluid content. Boundary fluid
reaction is the integrated volume increment, not a guessed Darcy flux gradient.
Independent archive verification reconstructs barycentric strain and total stress,
weak force/reaction and moment, consistent nodal storage/dilatation/Darcy and
fluid-content inventory. Homogeneous full-width drained top / impermeable base
Terzaghi solution gives an independently known pressure and settlement limit.
The equal-order P1/P1 formulation has declared positive-storage and small-strain
scope; no incompressible limit or field/3D/fault/plastic qualification. Mesh/time
refinement remains required. Results are a forward civil numerical research model,
not a calibrated reservoir subsidence or safety prediction.

    python -m examples.industrial_lpm.run --case layered_biot_2d --profile research --plan
    python -m examples.industrial_lpm.run --case layered_biot_2d --profile smoke --out results/biot2d

### Moving axisymmetric thermoelastic pipe integrity (refinement 15)

`axisymmetric_pipe_integrity` preserves the older integrated axial-pressure /
radial-heat and Lamé starter. This is a separate civil short-spool reference:
24×8 native annular thermal cells with variable wall thickness and ambient
exposure, signed axial fluid advection and conservative shared radial/axial
wall heat exchange across nonmatching receding annuli. Small recession is
driven by illustrative inner-wall temperature kinetics and exact removed
sensible enthalpy is accounted for. Axial end walls and unmatched stepped
thermal shoulder area are insulated. Coupling is one-way from FV pressure and
temperatures to a reconstructed continuous meridional Q4 FE mesh, using
matched logical cells (elementwise temperature). Actual 2×2 Gauss integration,
axisymmetric hoop strain, isotropic thermal expansion, sloped pressure traction
and equivalent right closed-end thrust, axial datum at the left end. Elastic
strain energy is diagnostic, not a transient mechanical energy balance.
Native histories store initial and final geometry, displacements, full
axisymmetric stress/strain, heat fluxes, force residual, and illustrative
complete-cycle inner-element stress range index. Independent analytical Lamé
and uniform free thermal expansion tests; no code-compliance, collapse,
fracture, well qualification or actual fatigue life claim. LPM queries are
**initial mesh coordinates only**; later mesh is output evidence, not inference
input; regression verifies corrosion cannot change query coordinates.

Run:
```bash
python -m examples.industrial_lpm.axisymmetric_integrity_convergence out/integrity-study
python -m examples.industrial_lpm.run --case axisymmetric_pipe_integrity --profile smoke --out out/integrity-model --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```
Higher research/large budgets are prospective, not claims of trained quality.

### Civil baffled two-pass shell-and-tube cooler (preset refinement 001)

The `shell_tube_cooler_baffled` case is an independent native conservative
row-mixed FV reference for the established `pp.presets.load("shell_tube_cooler")`
rating. Original rating and public API are unchanged. A physically fitting
triangular tube lattice forms two equal banks with separate first/return passes;
the shell path traverses actual rows in alternating segmental baffle
compartments, and the return header mixes by tube mass flow. Thermal history
is implicit native FV; pressure losses are Bell–Delaware and Darcy + explicit
minor-loss correlation, **not resolved 3-D CFD**. Geometry shows tube rings,
shell and hole-masked baffle planes; it is not a native CFD mesh. No local
flow separation, bypass/leakage jet, two-phase, plant or TEMA qualification.
The archived native cell energy/flow/exchange-area balance and pressure
closure are checked separately from the surrogate. The startup state is
an initially cold exchanger exposed to the fixed inlet temperatures for 30 s.

```bash
python -m examples.industrial_lpm.run --case shell_tube_cooler_baffled --profile research --out /path/to/campaign
```

A same-input resolution and time ladder is available through
`examples.industrial_lpm.shell_tube_baffled.run_convergence(folder)`.
Each case preserves exact geometry, raw thermal history, allocated path
losses and independent audit. A failed learned gate is a REJECT, not a
failed native reference or accepted operational model.

For CPU training, the geometry encoding is deterministic and stratified before
any fit: each physical tube contributes a surface point at both axial ends,
each shell ring contributes eight, and each physical baffle plane contributes
twelve. Full geometry and every native field query remain archived. This
limits attention cost without altering native labels. The first full-surface
fit was interrupted for compute cost before it produced any locked scores;
the representation budget was fixed before the separate 80-epoch replay.
Resume checkpoints and progress are enabled for this case.

### Civil formed-head vessel (preset refinement 002)

`PressureVessel.refined_reference()` is an optional separate reference; the
legacy pressure-vessel preset and its rating APIs are unchanged. The
`civil_formed_head_vessel` campaign solves actual full axisymmetric solid
shell with smooth ellipsoidal or hemispherical heads, normal-offset wall
thickness, and 2×2 Gauss Q4 elasticity under a modest prescribed static
pressure. Both heads and junctions are solved, not membrane-colored mockups.
Independently reconstruct pressure traction, weak form, stress, energy and
mid-cylinder closed-end Lamé limiting agreement; preserve the actual
meridional mesh and revolved three-dimensional display. No nozzle/saddle,
weld, gravity, plasticity, failure, allowable pressure, fatigue, or ASME
certification. Research and large budgets are plans, not trained or validated
models.

```bash
python -m examples.industrial_lpm.formed_head_convergence out/formed-head-study
python -m examples.industrial_lpm.run --case civil_formed_head_vessel --profile smoke --out out/formed-head-model --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

### Civil elevated water-main valve transient (preset refinement 003)

`civil_water_main_transient` is a separate actual conservative acoustic FV
reference for the legacy MOC preset `water_hammer_valve_closure`. The original
rating and API are unchanged. Linearized Korteweg elastic pipe, constant
cross-section and Darcy friction on the hydrostatic/piezometric steady state;
fixed upstream head and finite smooth downstream valve aperture. Archived
absolute pressure and flow are cross-sectional averages along a true arc-length,
elevated civil water-main path, not 3D CFD or wall stress. Independent dimensional
continuity/momentum and acoustic perturbation-energy ledger distinguish physical
friction, boundary work, numerical Riemann loss and time discretization correction.
Native histories fail closed outside single-liquid pressure domain; no cavitation,
air, rupture or pressure-design qualification. Benign low-amplitude frictionless
characteristic/arrival benchmark is independent of the FV recurrence.
Geometry-disjoint campaign targets final, minimum and maximum absolute pressure
and final flow, all from actual numerical histories.

```bash
python -m examples.industrial_lpm.run --case civil_water_main_transient --profile research --out /path/to/campaign
```

`examples.industrial_lpm.civil_water_hammer.run_convergence(folder)` stores
same-input spatial/temporal references and independent characteristic benchmark;
compare observable sensitivity rather than infer convergence from one grid.

### Civil centrifugal pump meridional passage (preset refinement 004)

`civil_pump_meridional_npsh` is a distinct conservative mixed RT0
axisymmetric potential-flow reference for `pump_npsh_cavitation`. The
existing catalogue duty/NPSH3 rating and API remain untouched. Actual
annular suction eye, curved meridional passage and radial outlet mesh;
every meridional element and cross-section conserves volume flow. The
pressure screen combines separate approximate prescribed swirl/Euler
work, upstream Darcy and internal losses with a single-liquid
Bernoulli/rothalpy relation and IAPWS vapor pressure. No self-consistent
rotating/blade momentum CFD, cavitation/vapor fraction, NPSH3 prediction,
impeller performance qualification or experimental validation. Below-vapor
screen results are preserved separately and never used as surrogate labels.
The steady model has no timestep; spatial convergence and straight
annular potential-flow analytical checks are appropriate instead.
Fixed geometry sampling represents both revolved walls and inlet/outlet
rings; the meridional query field is axisymmetric, not a blade flow field.

```bash
python -m examples.industrial_lpm.run --case civil_pump_meridional_npsh --profile research --out /path/to/campaign
```

`examples.industrial_lpm.pump_meridional.run_convergence(folder)` preserves
the actual curved-passage and straight nonrotating three-level studies.

### Civil viscous slurry curved bend (separate low-Re reference)

`civil_curved_particle_bend` implements a true circular toroidal sector,
with P1 finite-element cross-sectional solution of the developed azimuthal
Stokes equation, including the cylindrical metric and vector Laplacian term.
The no-slip velocity is normalized to the specified volumetric flow; the
computed pressure gradient and viscous dissipation must close the weak
equation and pressure-work balance. The Reynolds limit is 2, not general
high-Reynolds-number gas/sand flow. The legacy DNV gas bend preset is unchanged
and its legacy rating/empirical comparison does not validate this different
regime. `PipeBendErosion.refined_reference()` exposes the distinct solver.

Flux-weighted Sobol inlet parcels are advanced in Cartesian 3D with exponential
frozen-carrier Stokes drag and gravity/buoyancy. First contact and outlet
events are located within the step. Contact mass and total/normal incident
kinetic power are binned with exact toroidal surface-cell areas. Contact is an
absorbing boundary hypothesis, and incident power is an exposure indicator,
not calibrated erosive wall loss or service life. No secondary Dean flow,
finite-size collision correction, turbulence, particle interaction or rebound.
There is no claim of reproducing the high-inertia DNV gas/erosion benchmark.

```bash
python -m examples.industrial_lpm.run --case civil_curved_particle_bend --profile research --out /path/to/bend
```

`examples.industrial_lpm.curved_particle_bend_convergence.study(folder)`
preserves every native mesh/particle/time sensitivity run and the independent
straight Poiseuille limit. Mesh/step/sampling sensitivity failures are retained.
The LPM uses only initial fixed wall coordinates and specified input conditions;
the particle endpoints are labels/evidence, not inference features. Locked
checks include nonnegativity, incident normal-power ordering, incoming particle
supply and a hash-verified independent native ledger. No production approval.

### Finite multilayer steam line insulation (preset refinement)

The optional `steam_pipe_insulation_multilayer` case preserves the existing economic/catalogue preset. Actual axisymmetric steel, dry insulation and aluminum jacket solid heat conduction, cell-centred log radial resistances and axial fluxes, finite internal fluid film, nonlinear grey external radiation, prescribed axially varying ambient film and exposed annular end faces. Backward Euler with Newton iteration; all field histories and heat rates in native NPZ. Independent local and global dimensional ledger and analytical adiabatic uniform-film logarithmic series limit. No steam hydraulics, phase change, moisture, flange/support thermal bridges, azimuthal weather CFD, calibrated material/contact injury or plant qualification. The temperatures are supplied fluid and ambient conditions, not a steam pressure/quality prediction.

```bash
python -m examples.industrial_lpm.run --case steam_pipe_insulation_multilayer --out outputs/steam-insulation --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.steam_insulation_rz import run_convergence; run_convergence('outputs/insulation-study')"
```

### Solid civil bolted annular joint

`civil_solid_bolted_joint` is a separate native CalculiX reference for the
existing `bolted_joint_preload` preset. It represents two annular plates
with true clearance holes and a continuous volumetric fastener with circular
head/nut seats, explicit solid *PRE-TENSION SECTION and actual face-to-face
contact. The interplate interface is Coulomb frictional; head/nut seats are
explicitly frictionless to isolate the plate load path. The imposed axial
preload is force-controlled through the lateral displacement step, not a
locked pretension or tightening torque model. No threads, plasticity,
bearing after closing clearance, fatigue or qualification. `BoltedJoint.refined_reference(out_dir)`
exposes the native bridge without changing the previous beam preset API.

Native DAT integrated contact and section traction histories are retained,
not estimated from a plotted peak. The independent ledger compares each
contact force with the imposed preload, shear with the Coulomb limit, and
the reaction force with the upper plate and global equilibrium. The shank
stress-resultant is an extrapolated native section integral; compare it
with the independent imposed force and polygon area, retaining residuals.
A weak axial datum prevents an initially free rigid body; verify its force
is negligible. The LPM uses only initial geometry, input parameters and
fixed initial upper-plate interface query positions. The pressure sign,
clearance domain and independently replayed native contact ledger are
reported, not used to certify any joint.

```bash
python -m examples.industrial_lpm.run --case civil_solid_bolted_joint --profile research --out /path/to/joint
```
Requires actual CCX (set `PINNEAPPLE_CCX` if not on PATH). The executable
`examples.industrial_lpm.solid_bolted_joint_convergence.study(folder)`
records coarse/medium/fine results and thresholds, preserving failed
mesh sensitivity metrics. The analytic full-sliding limit is `mu * preload`
under the declared no-bearing model, not a general slip resistance rating.

### Civil water district extended-period hydraulics (preset refinement)

Optional `civil_water_distribution_eps` preserves the legacy two-loop rating and pumped-main reason case; it does not replace either. A synthetic 12-demand-node district with dual fixed-head sources, pump/check valve, controllable pipe loss and finite elevated tank; Darcy resistance uses prescribed constant friction factor, pressure-dependent demand and implicit tank storage. Native histories include nodal heads, edge flows, pump gain and delivered demand, with independently reassembled dimensional mass, head and hydraulic power/volume balances. Separate time discretization and graph subdivision invariance (not spatial CFD mesh convergence), independent flow-cycle nullspace snapshot at frozen delivered demand and tank head. No pressure waves, water quality, pump dynamics, field calibration, service certification or destructive applications.

```bash
python -m examples.industrial_lpm.run --case civil_water_distribution_eps --out outputs/civil-district --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.water_district_eps import run_convergence; run_convergence('outputs/district-study')"
```

### Civil plate-fin conjugate heatsink (preset refinement)

The optional `plate_fin_heatsink_conjugate` case preserves existing thermal optimizer, flow nodes and power-board/rating APIs. Real three-dimensional seven-fin solid and six air channels with separate FV material regions and conservative interfacial conduction, numerical cross-section no-slip Poisson velocity/pressure gradient on an eightfold refined cross-section with conservative cell-average projection, resolved air thermal advection, concentrated heater patch, TIM contact and optional bonded-fin and exterior base side thermal losses. Steady fully-developed laminar flow, not developing/turbulent CFD, fan/manifold, buoyancy/radiation or real component qualification. Pressure loss target is a scalar repeated per query, not a local pressure field. Analytic rectangular duct Fourier conductance and separate constant-h insulated-tip fin FV/cosh limit; independent dimensional heat and momentum/flow audits.

```bash
python -m examples.industrial_lpm.run --case plate_fin_heatsink_conjugate --out outputs/conjugate-fin --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.plate_fin_conjugate import run_convergence; run_convergence('outputs/fin-study')"
```

### Resolved civilian power PCB and package junctions

`civil_resolved_pcb_junction` is a distinct native thermal reference for
`power_pcb_junction`. Unlike the existing calibrated two-resistance package
models, it explicitly resolves two idealized silicon dice, die attach,
leadframe, solder and mold with a four-layer board stack-up (copper top pads,
two full inner copper planes and bottom copper plane, anisotropic FR4) and
square filled-via equivalents of equal circular cross-sectional area.
All block and via boundaries coincide with the orthogonal FV mesh.
The package materials are generic illustrative coefficients, not a vendor
package drawing or measured qualification. Surface convection is prescribed
Robin heat transfer, not resolved airflow; no radiation or electric circuit
solution. The legacy `PowerPCB` and `power_board` reason case are unchanged;
`PowerPCB.refined_reference()` is the separate native entry point.

The signed internal power is computed once per shared face from the two
half-cell conduction resistances and explicit material-interface areal
resistance. Every exposed face uses its half-cell resistance plus film
resistance. Independent local and overall energy balance, material volumes,
source placement and analytical one-dimensional series resistance
are checked. The apparent junction rise per own input power is reported
with two simultaneous sources; it is not an isolated Rja or certified
maximum junction temperature. All actual cell coordinates are initial
geometry; there is no field-derived geometry or data leakage. Each output
heat-flux vector is a signed arithmetic average of the two oriented
face fluxes per axis, not a local fitted gradient.

```bash
python -m examples.industrial_lpm.run --case civil_resolved_pcb_junction --profile research --out /path/to/pcb
```

The locked model temperature field is independently replayed through the
face conductance/Robin operator for overall and local power balance and
consistency of its predicted heat-flux vector. The study
`examples.industrial_lpm.resolved_pcb_package_convergence.study(folder)`
records three genuine spatial refinement levels in all three axes and
independent layered resistance. Failed numerical and surrogate gates are
retained without postprocessing; no field validation or industrial approval.

### Civil steel footbridge frame (preset refinement)

Optional `steel_footbridge_frame` preserves the original rating and reason-case API. Actual two longitudinal I girders and physical crossbeam stations in a 3D six-DOF Euler-Bernoulli frame FE, consistent distributed mass/load, noncomposite deck tributary gravity and pedestrian service load, modest transverse imbalance, pin/roller translational supports, static and first eight elastic modes. Native fields include reactions, consistent nodal loads, eigenpairs and geometry; deck surface is a nonstructural load/mass envelope, not shell stiffness. Elastic eigenfrequencies include deck and steel mass, not simulated crowd dynamics. Independent simple-beam static/modal analytical limit and longitudinal refinement keeping physical crossbeam positions fixed. No local plate/connection stresses, warping, buckling, nonlinear strength, vibration comfort or structural code certification.

```bash
python -m examples.industrial_lpm.run --case steel_footbridge_frame --out outputs/footbridge-frame --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.footbridge_frame import run_convergence; run_convergence('outputs/frame-study')"
```

### Civil finite circular coupon eddy-current laboratory reference

`civil_finite_eddy_coupon` adds a finite nonmagnetic round metal coupon
with optional centered flat-bottom recess and finite air-core annular
current source. Unlike the original infinite-plate reference, actual
specimen edges, recess and source are aligned to an r-z finite-volume
mesh. The harmonic convention is exp(i omega t), azimuthal vector
potential Aphi and eddy current Jphi=-i omega sigma Aphi; current amplitude
is peak phasor, not RMS. The vector-Laplacian curvature term and cylindrical
face/volume weights are retained; a finite outer Dirichlet air-box is
explicit and separately varied. The air-only and intact specimen references
are solved on the exact same mesh, so the recess contrast uses paired
numerical data, not a remeshed or fitted signal.

Native real input power equals integrated average Joule loss and the
reactive input equals the discrete curl-energy expression. Face magnetic
flux reconstructed conservatively from a common vertex streamfunction
r Aphi has a separately checked divergence ledger; this is a flux
reconstruction, not a higher-order resolved vector B finite element.
An independent analytical complex planar finite-slab diffusion solution
and e-fold skin-depth amplitude are compared against a one-dimensional
FV reference. Three spatial levels and three air-box sizes are archived
with explicit tolerances and failures. Actual 3D views faithfully revolve
axisymmetric data, not a nonaxisymmetric crack calculation.

The original `eddy_current_skin_inspection` preset API remains unchanged.
`EddyCurrentInspection.refined_reference()` is a separate stationary
civil laboratory case, not instrument tuning or experimental detection
qualification. The LPM uses original geometry and metal meridian cell
centres; outputs complex Aphi/Jphi and dissipated power density. Learned
current and Joule constitutive equations, nonnegative power and integrated
Joule accuracy are verified on locked groups. This does not establish
learned full-domain Maxwell residual or deployment approval.

```bash
python -m examples.industrial_lpm.run --case civil_finite_eddy_coupon --profile research --out /path/to/coupon
```

`examples.industrial_lpm.finite_eddy_coupon_convergence.study(folder)`
preserves all native field/mesh/paired-reference data and actual
revolved visual evidence.

### Civil surface-PM servo nonlinear magnetostatic reference (preset refinement)

Optional `civil_spm_servo_magnetic` retains the original nonlinear SPMMotor rating/API. Actual four-pole, 24-slot rotor/stator/shaft/airgap with aligned angular pole and slot interfaces, native moving-band nonlinear P1 magnetostatic FEM, radial ring subdivision preserving the one moving band, illustrative prescribed magnet and copper temperatures (Br and copper resistivity only). Active-stack instantaneous DC copper loss, balanced winding, actual no-load phase reference and loaded state; independently replay magnetic weak stationarity, nonlinear energy, curl/normal-flux continuity and slot currents, separate Maxwell annuli and fixed-current derivative coenergy, analytic Ampere-law round-wire limit. No end turns, speed-dependent losses, motor thermal solution, demagnetization, drive or mechanics, rated motor or field qualification. Complete native mesh/fields stored, deterministic <=150 triangles per eight material categories for LPM (sample-weighted metrics), global torque and copper loss scalars. Geometry context <=512 material interface points.

```bash
python -m examples.industrial_lpm.run --case civil_spm_servo_magnetic --out outputs/civil-servo --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.servo_magnetic_refined import run_convergence; run_convergence('outputs/servo-study')"
```

### Civil road EV nonlinear V-IPM complete electrical-period reference

`civil_ipm_period_loss` reuses the existing conforming full 48-slot/8-pole
nonlinear moving-band `IPMMachine` and its published road-hybrid geometry
source. It varies airgap, magnet dimensions, stack length, temperatures,
current and speed within a narrow civil EV research domain; it does not
replace the existing `ipm_traction_motor` preset. The separate
`IPMTraction.refined_reference()` executes this native study. Geometry
sector validity and the uniform full electrical-period sampling grid are
checked before solving.

Native material curves are the existing M400-50A electrical steel and
NdFeB recoil data from the pyleecan 1.4.2 material library (Apache-2.0).
Prescribed copper and magnet temperatures are not thermal coupling.
A complete angle history of the actual nonlinear FE potential and flux
is recorded; an independent weak-form/source-work replay, Dirichlet
boundary and shared-normal flux continuity are checked. Maxwell
air-gap traction from both annuli, independent dq conversion torque
and fixed-phase-current fourth-order virtual work compare separate
postprocessings of the fields. Active-stack DC copper dissipation is
integrated from current density with fill correction and independently
compared with phase circuit I²R. The first electrical harmonic of the
element-frame B waveform is projected onto its ellipse axes, and the
catalogue loss interpolation is independently replayed. The fraction of
material amplitude outside the catalogue and B-H range is explicitly
reported and gated; it is not a calibrated loss estimate. Higher
harmonics (notably rotor slot ripple), magnet eddy, end turns, winding AC
loss, PWM, demagnetization and coupled temperatures are not included.
No rated efficiency, production or vehicle qualification.

The model queries initial native triangle centres in eight geometric
material categories. Local B is at the initial rotor position; torque,
dq flux and copper/fundamental stator iron loss are global scalar
targets repeated at query points, not local quantities. No field-derived
geometry features. Locked magnetic magnitude, scalar constancy, dq
torque and passive loss gates accompany native evidence. The actual
native mesh/angle convergence script
`examples.industrial_lpm.civil_ipm_period_loss_convergence.study(folder)`
compares three mesh levels and three full-period sampling levels, retaining
failures and the independent Ampere-wire P1 analytical limit.

```bash
python -m examples.industrial_lpm.run --case civil_ipm_period_loss --profile research --out /path/to/ipm
```

### Fixed civil stationary S809 low-Re numerical laboratory (separate preset refinement)

The optional `civil_stationary_s809_low_re` case does **not** replace the Re4e6 rating or generic CST API. Fixed public civilian wind-energy S809 section, numerical coordinates from D. M. Somers, NREL/SR-440-6918 (1997), [Table 2](https://digital.library.unt.edu/ark:/67531/metadc681921/m1/20/). Only specimen scale and finite circular chamber size vary; no shape, angle or flight optimization. Actual steady low-Re viscous-liquid FEM P2/P1 with prescribed uniform outer boundary and stationary no-slip specimen, pressure gauge and independently reassembled weak momentum/continuity/energy. Separate exact circular Couette creeping-flow reference, wall-normal grid grading sensitivity. The archived full solution and LPM refer to Re .2–5 only; no matched wind tunnel experimental validation, high-Re turbulence or airfoil performance claim.

The optical/public Delft report [test conditions, p.7](https://digital.library.unt.edu/ark:/67531/metadc681921/m2/1/high_res_d/437668.pdf#page=12) covers Re1–3 million and smooth/free or fixed-transition cases. `prepare_stationary_rans` prepares exactly one fixed Re1e6 S809 case using the existing OpenFOAM/gmsh adapter if available, does not run it, and fails closed if unavailable. Fully turbulent SST wall functions do not match free/forced transition details; no RANS validation or numeric experimental comparison is made here.

```bash
python -m pip install 'pinneapple[duct]' gmsh
python -m examples.industrial_lpm.run --case civil_stationary_s809_low_re --out outputs/s809-lab --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.stationary_wind_section_lab import run_convergence; run_convergence('outputs/s809-study')"
```

### Stationary civil laboratory finite-span rectangular coupon

`civil_stationary_duct_coupon` is a *separate* 3D research reference for a
fixed generic rectangular specimen in a viscous-liquid laboratory duct. It
does not solve or validate the legacy 2D `aircraft_wing_aerodynamics` preset
and supplies no airfoil, aerodynamic force, airborne performance, or optimization.
The true finite specimen obstructs a subset of the y-z cross-section, with
fluid around all transverse sides.

The native sparse staggered face finite-volume Stokes solver imposes balanced
sinusoidal inlet/outlet velocity profiles and stationary no-slip walls, with
zero volume-mean pressure gauge. Re <= 0.1, constant viscosity and density,
aligned mesh boundaries and stationary flow only. Face velocities, cell pressure,
fluid mask and true surface facets are archived; solid pressure zero values
are masked sentinels, never training labels. Verify discrete face continuity,
momentum residual, viscous work, boundary conditions, and cell reconstruction.
An independently prescribed manufactured empty-duct sinusoidal velocity and
body force provides a separate numerical check. Spatial sensitivity tests are
not experimental validation; local stress is not predicted. The centered
specimen permits vector mirror symmetry as an additional learned-field gate.
Full learned face conservation cannot be inferred from learned cell averages.

```bash
python -m examples.industrial_lpm.run --case civil_stationary_duct_coupon --profile smoke --out outputs/coupon --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.stationary_duct_coupon import run_convergence; run_convergence('outputs/coupon-study')"
```

Research/large budgets are plans, not evidence of accuracy. The legacy PDE is
unchanged and no native aircraft reference claim is made.

### Stationary civil hollow building-member laboratory reference

`civil_stationary_building_box` is a separate civilian building/shelving material
test, not a validation or replacement of the legacy aircraft preset. True
rectangular hollow 3D hexahedral mesh, independently resolved wall and web
cells, ideal fixed clamp, uniform downward body force with the declared
integrated line load, small-strain isotropic solid elasticity. The
incompatible-mode hexahedral implementation is used; native inner-wall and
outer-wall faces and full nodal fields are archived. Force, moment, work/energy,
free-node weak equilibrium, material volume and constitutive extrapolation
replay are checked. An independent slender Euler–Bernoulli limit and three
spatial resolutions quantify numerical sensitivity. Clamp-edge stress peaks
can remain mesh sensitive. The native nodal stress is extrapolated/averaged;
no material certification, plasticity, weld, buckling, fatigue or real
structural safety claims. No flight or aircraft scope.

```sh
python -m examples.industrial_lpm.run --case civil_stationary_building_box --out outputs/civil-box --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.civil_building_box import run_convergence; run_convergence('outputs/box-study')"
```

Geometry-heldout split, native versus baseline and surrogate gates do not
imply experimental validation or deployment authorization. Surrogate clamp,
magnitude, nonnegative stress and raw stiffness/force residual are separately
screened, without any corrective projection.

### Civil stationary porous ventilation screen bank

`civil_porous_screen_bank` is a separate laboratory example of a fully
porous rectangular stationary specimen with two staggered lower-permeability
screen segments, using constant-property isothermal Darcy flow. It is **not**
a compressor blade-row, cascade, free-flow CFD or rotating machine simulation,
and does not validate the legacy compressible PDE preset. There is neither
compression nor machinery performance, optimization or flight capability.

Native two-dimensional cell-centred pressure and harmonic face conductance
produce signed volumetric flow through an explicit fixed physical depth.
The exterior side boundaries are sealed, inlet and outlet have prescribed
gauge pressures. The two material rectangles are resolved exactly at every
grid; extruded geometry context does not imply a 3D velocity solution.
Pressure-work equals summed face hydraulic dissipation; this is a mechanical
balance, not a temperature or compressible total-energy equation. The
sqrt(K)-based pore Reynolds proxy is an explicit limitation rather than
measured pore dimensions. The independent uniform and full-width layered
series-pressure limits are exact for the Darcy model. Local and global
continuity, pressure limits, face conductance and work have independent replay.
Locked learned pressure predictions are used without clipping to reconstruct
face flux, closure, pressure work and consistency of predicted cell velocities.

```bash
python -m examples.industrial_lpm.run --case civil_porous_screen_bank --profile smoke --out outputs/porous-screen --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.civil_porous_screen_bank import run_convergence; run_convergence('outputs/porous-screen-study')"
```

Numerical evidence only, no empirical permeability, installed ventilation
specification, compressor efficiency or field-performance claim.

### Stationary civilian compressed-air utility receiver

`civil_stationary_air_utility` is a **separate** benign industrial workshop/process
utility reference, not a validation or replacement of legacy axial-compressor
meanline. It intentionally has no rotor, stage, blade, compressor map,
propulsion or structural vessel design. Prescribed small mass flow and demand
duty, ideal-gas thermodynamics, illustrative isentropic compressor efficiency,
lumped aftercooler UA and resolved radial metal wall thermal cells. True
cylinder + hemispherical-end area/volume and inner/outer film heat loss.
Implicit midpoint integration conserves extensive gas mass and sensible energy,
includes compressor work and aftercooler rejection, and independently replays
local wall balances and EOS. Insulated constant-demand blowdown is an analytic
ideal-gas limiting case. Separate spatial and time sensitivity runs.
Native query x = barrel length × time/duration, not a spatial axial field;
geometry points are actual receiver context. The seven label channels are temporal
(receiver pressure, gas and capacity-weighted wall temperature, mass and
integrated energy terms). Generic geometry-context plates show encoded time
samples; interpret them as histories, not spatial pressure maps. Full radial
thermal cells and time-resolved midpoint fluxes remain in native archives.
No real compressor or receiver qualification, pressure rating, safety-relief
sizing, plant calibration or experimentally validated claims.

```sh
python -m examples.industrial_lpm.run --case civil_stationary_air_utility --out outputs/civil-air-utility --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.civil_air_utility import run_convergence; run_convergence('outputs/air-utility-study')"
```

### Stationary civil viscous laboratory flow distributor

`civil_stationary_flow_distributor` is a separate generic stationary
civilian laboratory duct with a fixed rectangular downstream divider providing
two outlet sections into pressure-controlled reservoirs. It is not a
rotating compressor stage, blade passage, gas turbine, propulsion,
performance design or compressible flow reference, and cannot validate the
legacy rotating-stage PDE. The model has true 3D fluid cells, staggered
velocity faces and a pressure-traction boundary, not a duplicated 2D slice.

The incompressible Stokes equations apply only within the explicit low-Re
pressure-scale envelope, with constant viscosity and density. The free normal
velocity at inlet and outlet is determined by reservoir pressure traction,
with zero normal derivative there and stationary tangential boundaries.
No-slip walls use reflected ghosts on the aligned Cartesian mesh. Boundary
pressure work and positive pairwise discrete dissipation are verified
independently, with local face continuity, momentum and cell reconstruction.
The straight rectangular duct with uniform outlet traction gives an
independent Fourier-series flow limit. The split case is not covered by that
analytical solution; mesh sensitivity is separately evaluated. The geometry
envelope includes opening facets as context, not impermeable boundary tags.

The grouped LPM queries only fluid cell centres, not solid sentinels. Learned
cell-centre section balance, mirror symmetry and speed identity are checked
without modifying predictions; exact local face continuity and learned PDE
verification are not implied. No empirical calibration or operational
qualification.

```bash
python -m examples.industrial_lpm.run --case civil_stationary_flow_distributor --profile smoke --out outputs/distributor --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.civil_stationary_flow_distributor import run_convergence; run_convergence('outputs/distributor-study')"
```

### Civil solid axisymmetric material compression coupon

`civil_axisymmetric_compression_coupon`: unpressurised stationary solid
cylinder laboratory material test under benign nonuniform compressive top
traction and ideal frictionless flat support. Full axis regularity
(u_r(0,z)=0), radial/axial displacement, hoop strain, true `2*pi*r`
measure, actual sparse axisymmetric Q4, and three-point Gauss quadrature.
Uniform top traction admits independent exact homogeneous compression and
Poisson expansion. Native Gauss stress, recovered nodal stress and force/energy
ledger, actual revolved mesh surface context, meridian queries at (r,0,z), not
full 3D solid simulation. Three mesh levels compare response; local recovered
nodal stress is averaged and not exact boundary stress. No pressurised cavity,
plasticity, damage, structural rating, real material calibration or experimental
qualification. The existing public generic FEM axisymmetric preset now handles
explicitly mapped complete top axial traction; unsupported Neumann conditions
fail closed and solid-axis radial regularity is enforced.
```sh
python -m examples.industrial_lpm.run --case civil_axisymmetric_compression_coupon --out outputs/compression --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.civil_solid_compression import run_convergence; run_convergence('outputs/compression-study')"
```

### Civil agricultural smooth-wheel soil-bin contact

`civil_agricultural_soil_bin` is a separate low-speed stationary laboratory
single smooth rigid wheel/soil-bin test, not a rover benchmark, landing
case, vehicle model or operating recommendation. All soil inputs are
synthetic Earth laboratory values; the existing legacy Bekker-Wong and
imported terramechanics benchmark are preserved and not validated by this
new parameter domain.

The linear Bekker pressure-sinkage law (n=1, cohesion modulus N/m²,
friction modulus N/m³) and sign-aware Janosi-Hanamoto shear are evaluated
on a piecewise midpoint angular-by-width contact quadrature. Uniform
width stress is explicit; a true closed cylinder surface and actual
prescribed sunk geometry are archived, not a 3D soil continuum or tread
solution. The model encoder receives initial wheel geometry; known input
sinkage and slip define contact query support. No predicted future geometry
is an encoder feature. Force and moment integrals are compared to the
independent existing adaptive quadrature with fully overwritten soil
coefficients, plus an analytical front-region n=1 normal pressure
integral. Width-doubling invariance reflects the model assumption, not
observed transverse soil behavior.

Power work identity is checked as input rotational moment times angular
speed minus signed horizontal force times translation speed, equal to
integrated tangential shear power plus signed normal traction work.
The normal term is a constitutive work proxy rather than resolved soil
energy storage or heat. Pressure, Mohr-Coulomb shear cap and
nonnegative shear work are independently replayed; zero slip does not imply
zero pull or local shear in this empirical model. Load is prescribed
sinkage, resulting vertical reaction is not externally calibrated.
Learned field gates replay forces/moment/work from raw contact tractions
and require global resultants to be constant across query points.

```bash
python -m examples.industrial_lpm.run --case civil_agricultural_soil_bin --profile smoke --out outputs/soil-bin --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.civil_agricultural_soil_bin import run_convergence; run_convergence('outputs/soil-bin-study')"
```

No experimental soil validation, tire/tread mechanics, machine or vehicle
performance qualification.

### Mathematical European log-price call-put PDE

`european_log_price_call_put` is separate from the existing call-only
`black_scholes_1d` S-grid CN/Rannacher reference. A log-price constant-coefficient
FD scheme solves European call and put independently with nonzero constant
dividend yield and signed rate within the declared mathematical domain.
Finite log-endpoint asymptotic Dirichlet values, exact terminal payoff, two
backward Euler startup half-steps and CN; discrete recurrence and boundary
replay, mathematical price and Greek parity/bounds; independent closed-form
comparison, separate space/time/domain studies and legacy call overlap.
Numerical delta/gamma are computed only at interior positive-time nodes;
payoff kink has no Greek labels. Complete native field/time grid saved, query
subset up to 39×25 points declared before learning. Values normalized by strike,
delta dimensionless, gamma multiplied by strike. Query x=log(S/K),
y=remaining years, z=0 (abstract 2D, not metres or physical geometry). No early
exercise, exotic payoffs, market data, forecast, investment or trading
recommendations, or operational valuation claims.
```sh
python -m examples.industrial_lpm.run --case european_log_price_call_put --out outputs/european-log --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.european_log_pde import run_convergence; run_convergence('outputs/european-log-study')"
```

### Fixed-wall conservative one-dimensional Burgers

`burgers_fixed_wall_conservative` is an academic dimensionless reference
on x in [-1,1] with u(-1,t)=u(1,t)=0, viscosity >0 and an odd two-sine
initial condition. The existing `burgers_1d` academic preset and
`burgers_in_viscosity` / `burgers_fdm_reference` pipelines retain their
public API/grid and use the same conservative fixed-endpoint reference
kernel. This is distinct from the existing periodic [0,1) operator
benchmark with random periodic initial functions; its ETDRK4 solver,
datasets and aliases are unchanged.

The conservative nodal flux is (a²+ab+b²)/6 minus physical viscosity
times the face jump divided by dx and minimum extra monotone dissipation
if the physical diffusion is insufficient. SSPRK2 automatically uses
stable substeps and preserves requested output times. Scalar constant
Dirichlet endpoints must agree with the initial condition; unsupported
boundary types are refused. The native ledger accounts for interior
nodal control volumes, boundary-adjacent numerical dual faces (not exact
continuous wall flux), physical/numerical energy dissipation, and the
positive, explicitly calculated Runge-Kutta energy defect. Independent
generalized Cole-Hopf heat-kernel quadrature provides the continuum field
reference, with a second quadrature level. Space refinement uses fixed
maximum timestep, while time refinement uses a finer discrete solution
on the same grid; the latter is not a continuum convergence proof.

The LPM grouping mechanism holds out joint initial-condition amplitude,
second sine coefficient and viscosity combinations, not entire disjoint
marginal ranges or physical CAD geometries. Input is the known initial
condition graph; query (x,t,0) embeds mathematical coordinates only.
Every native substep is archived. Locked gates check fixed endpoints,
initial field, maximum bound, odd symmetry, integrated mass symmetry and
monotone sampled energy. No full learned continuous PDE residual is
implied.

```bash
python -m examples.industrial_lpm.run --case burgers_fixed_wall_conservative --profile smoke --out outputs/burgers --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.burgers_fixed_wall import run_convergence; run_convergence('outputs/burgers-study')"
```

### Slow civil solid rotor and opposed pad thermal laboratory

`civil_solid_rotor_pad_thermal` is a separate transient numerical bench-scale
thermal study, not replacement or validation of `car_brake_thermal` legacy
PDE or `brake_rotor` steady vent-fin surrogate. Finite solid annular disc,
integral extended hub, two finite stationary solid sector pads. Actual 3D
cylindrical volume, radial/axial/periodic azimuth face conductances, prescribed
slow rotation modelled as conservative periodic upwind transport of rotor
material heat past stationary pads. Two prescribed heat-on pulses; specified
total heat, illustrative rotor/pad partition and finite switched contact
conductance. Exposed convection and contact-face cooling on release.
Implicit thermal solver, geometric volume/contact-area and independent
local/global energy replay; analytic insulated uniform heating limit and
separate spatial/time sensitivity. Local peaks affected by mesh/angular
numerical diffusion. Full native time history and cell volumes preserved;
geometry context faceted actual surface, no air mesh. Peak/final cell
temperature, earliest discrete peak time, total ambient heat scalar repeated.
No CFD of vents, friction/contact force, wear, stress, actual deceleration,
emergency stops, fade, operational recommendations or certification.
```sh
python -m examples.industrial_lpm.run --case civil_solid_rotor_pad_thermal --out outputs/rotor-pad --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.civil_rotor_pad_thermal import run_convergence; run_convergence('outputs/rotor-pad-study')"
```

### Civil passenger car stationary scale-model viscous tunnel

`civil_car_scale_tunnel` is a distinct stationary **viscous-liquid** laboratory
passenger-car model with a synthetic rounded body/cabin and four stationary
wheels, voxelized on an actual 3D grid. It is not the 2D high-Re
`car_external_aero` moving-ground air problem, Ahmed-body or Windsor
experimental/reference geometry. OpenFOAM was not available in the execution
environment; no claim of native high-Re RANS, drag, lift, road performance
or experimental agreement is made. Existing high-Re API and benchmarks remain.

The validated stationary distributor Stokes kernel is reused through a
checked, connected Boolean fluid mask with fully open pressure-traction
reservoir faces. Tunnel walls/ground and scale model are fixed no-slip
boundaries; no rotating wheels. The mesh is deliberately staircase geometry;
body, cabin and each wheel must occupy native cells for a training case.
Geometry surfaces describe the actual exposed voxel faces and chamber
context. The model does not claim local curvature or fine boundary-layer
resolution. Independent high-resolution geometry volume sampling is
compared across flow meshes, alongside integral viscous work and flow;
the separate empty rectangular duct analytical limit does not validate
obstructed flow directly. Actual 3D staggered velocities, pressure, fluid
mask, constituent part IDs and exposed surfaces are archived. The native LPM
campaign varies tunnel extent as a geometry-group parameter and rejects
identical float32 model-space surfaces assigned to different nominal groups.

Locked learned cell-query checks include section-integrated mass flux,
lateral reflection symmetry and speed identity, not full local momentum,
no-slip or learned face continuity. Research-only; experimental
high-Re wind tunnel data remains an independent future path.

```bash
python -m examples.industrial_lpm.run --case civil_car_scale_tunnel --profile smoke --out outputs/car-scale --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.civil_car_scale_tunnel import run_convergence; run_convergence('outputs/car-scale-study')"
```

### Civil A-arm cyclic elastic laboratory coupon

`civil_control_arm_cyclic_lab` is a separate real solid A-arm material laboratory
case, not validation/replacement of legacy `car_suspension_fatigue` rectangular
plane stress or `suspension_arm` closed-form cantilever inverse case. Gmsh OCC
conforming tetrahedral geometry: two legs, three cylindrical lugs and bores,
constant thickness. Native isotropic linear elasticity, ideal fixed inner bore
surfaces and uniform distal bore traction; two separate fully reversed
proportional lab load blocks. Stress amplitude is von Mises of half tensor range
for each block, and illustrative uncalibrated Basquin/Miner mathematical index.
Independent force/moment/energy/constitutive/cycle replay, CAD volume and bore
area checks, beam analytical limit, mesh sensitivity and S-N coefficient
sensitivity. No actual vehicle dynamics, bushing/bearing contact, fatigue
calibration, mean stress, crack growth or service life/safety claim.
All native stresses and strain tensors archived; at most 1000 deterministic
actual tetrahedron centroid queries, sampled-field metrics and
log1p(1e10 × cumulative illustrative index). No pointwise stress reconstruction.
Gmsh Python bindings are research-only optional extra `gmsh`; respect existing
repository Gmsh license boundary ADR for commercial use.
```sh
python -m examples.industrial_lpm.run --case civil_control_arm_cyclic_lab --out outputs/civil-arm --geometries 10 --conditions 2 --epochs 80 --width 48 --code 24 --attention-layers 2 --ensemble-heads 4 --holdout-fraction .3 --locked-fraction .5
python -c "from examples.industrial_lpm.civil_control_arm_lab import run_convergence; run_convergence('outputs/civil-arm-study')"
```

Optional independent P2 follow-up (no change to P1 LPM labels or checkpoint):
```sh
python -c "from pinneapple_simulation.numerical_solvers.civil_control_arm_p2 import compare_p2; compare_p2('outputs/civil-arm-p2')"
```
Uses existing TetFEM curved tet10 isoparametric volume/surface operators and
quadrature-consistent distal load. Native Gauss and volume-weighted element
stress/index separately archived; all sampled Jacobians positive and force and
energy replay checked. Nominal two-level independent comparison only, no
asymptotic mesh convergence or revalidated P1 surrogate claim. Research only.

### Transient 3D rectangular pressure-driven laboratory duct

`transient_rectangular_duct` extends the stationary staggered Stokes solver
with actual three-dimensional face-dual inertia, pressure traction and an
implicit midpoint time integrator. The pressure drive starts from rest,
steps to a lower positive pressure at T/4 and shuts off at T/2. All events
align with the time grid. This is **not** the legacy developing
`channel_flow_3d` product-parabolic inlet, steady Navier–Stokes or
`outlet="legacy_pressure_gradient"` dp/dn=0 problem. The established
mixed Taylor–Hood P2/P1 natural-traction reference and optional fixed-pressure
OpenFOAM route retain their existing APIs. This separate developed
pressure-driven creeping-flow reference does not validate them.

A true sparse 3D mixed system uses one mass per staggered velocity face,
half volumes on open normal faces, zero wall velocity, and pressure
traction at both openings. Pressure is a midpoint Lagrange multiplier
and archived as such; velocity is an endpoint state. Native verification
replays momentum, local face divergence, boundary conditions and signed
pressure work, positive discrete viscous dissipation and kinetic storage.
No nonlinear inertia/turbulence is included. The independent double-sine
Fourier solution of the fully-developed rectangular unsteady Stokes
equation validates axial velocity and volumetric flow; a higher series
truncation tests the analytical calculation. Space and fixed-grid
temporal refinement are separate.

Model queries are fixed 3D spatial cell centres with three explicitly
declared axial snapshots (T/4, T/2, T) and active pressure at the last
midpoint before T/4. The full native velocity and pressure midpoint
histories remain available. Learned checks replay section-integrated flow,
axial invariance, transverse reflection, shutdown energy, nonnegativity
and independent active linear pressure. No full learned local transient
PDE, learned face balance, industrial or experimental approval is implied.

```bash
python -m examples.industrial_lpm.run --case transient_rectangular_duct --profile smoke --out outputs/transient-duct --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.transient_rectangular_duct import run_convergence; run_convergence('outputs/transient-duct-study')"
```

### Local atmospheric shallow-water channel (preset refinement 29)

`local_atmospheric_shallow_water` is a separate native local SI f-plane reference, not a replacement for legacy `climate_atmosphere_2d`. The latter exposes degrees as x/y while its differential equation is written with SI gravity and Coriolis terms; the longitude periodicity is a comment and pole zero-gradient conditions are not impermeable walls. Its API is unchanged. The new solver explicitly uses metres, seconds, a flat hydrostatic single-layer wet channel, periodic zonal boundaries, reflected normal wall momentum, second-order limited finite volume/SSPRK2 and symmetric exact Coriolis rotation. It preserves every native substep and separately evaluates dry-state/CFL, mass, wall normal flux, momentum impulse closure, available energy growth and numerical dissipation. The linear traveling wave is independent only in the small-amplitude nonrotating limit; the geostrophic control quantifies imbalance of the numerical scheme. No sphere, vertical stratification, moisture, radiation, climate/forecast prediction or physical validation is claimed. Native model queries use area-conservative 2x2 block averages and seven report times encoded in a mathematical third coordinate. Run `python -m examples.industrial_lpm.run --case local_atmospheric_shallow_water --out runs/local_atmosphere`; studies use `atmospheric_channel.run_convergence(folder)`.

### Idealized transient linear barotropic beta-plane gyre

`transient_beta_plane_gyre` is a distinct time-dependent mathematical
extension of the existing steady Stommel `climate_ocean_gyre` preset;
the fitted steady solver and aliases remain unchanged. The dimensional
equation is ∂t Δψ + β ψ_x + r Δψ = curl(τ)/(ρH), velocity convention
u=-ψ_y, v=ψ_x. Constant depth and properties, rectangular impermeable
streamfunction boundaries ψ=0, prescribed separable sine basin mode initially,
wind forcing step-down at T/4 and shutdown at T/2. No nonlinear
advection, realistic coastline, stratification, climatology or forecast.

A symmetric discrete Dirichlet Laplacian and skew centered beta derivative
give an implicit midpoint vorticity update. The dimensional scaling uses
L, r⁻¹ and Ψ=(τ₀π/W)/(ρH)·L²/r. The independent replay derives normal
edge transport from actual streamfunction differences; finite-volume
continuity cancels exactly, and no-normal transport follows ψ=0 wall
values. Vorticity on interior nodes and integrated signed circulation
record drag, beta and midpoint wind forcing rather than imposing a
fabricated conserved integral. The dimensional energy is
ρH·∫|∇ψ|²/2 dA; Rayleigh dissipation, wind work and the skew beta term
are separately replayed. The manufactured exponential sine mode uses a
**continuous** analytic source, not the discrete residual. Spatial
refinement of that mode, actual wind-case sensitivity and fixed-grid
temporal refinement are reported independently.

Model groups are joint basin size and initial-amplitude parameters;
physical forcing/drag/density/depth are operating inputs. Three declared
ψ snapshots are predicted on all physical x/y nodes (third coordinate
zero is a mathematical geometry embedding, not a 3D ocean). Learned
wall ψ and derived wall-normal flow and unforced shutdown energy-decay
checks are applied without clipping. Exact discrete transport divergence
is algebraic for any streamfunction, and is not evidence of learned
local vorticity/PDE validation. All native midpoint forcing, ψ histories,
SI vorticity and face velocities are archived.

```bash
python -m examples.industrial_lpm.run --case transient_beta_plane_gyre --profile smoke --out outputs/gyre --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
python -c "from examples.industrial_lpm.transient_beta_plane_gyre import run_convergence; run_convergence('outputs/gyre-study')"
```

Only an idealized academic numerical reference, not a climate forecast,
ocean-state estimate or field-validated model.

### Finite CPU package and heatsink transient (preset refinement 31)

`cpu_package_cooldown` adds a distinct transient solid assembly: centered silicon die, lower TIM, copper spreader, upper TIM, full aluminum base and five extruded fins. All footprint and material interfaces are conforming planes; actual cell volumes, exterior faces and contact resistances are saved. Uniform die volumetric power is stepped on and off; backward-Euler conservative FV conducts heat through finite layers with prescribed ambient Robin films. The lower die face is insulated in this benchmark. The existing steady `cpu_heatsink_thermal` API remains unchanged; it specifies aluminum conductivity only and its displayed junction approximation is not a measured product rating. Unlike the existing plate-fin CHT/PCB benchmarks, this adds CPU stack thermal inertia and cooldown. It does not resolve air velocity, fans, motherboard/package substrate, real TIM contact calibration or safe CPU power. Independent planar series resistance including uniform volumetric silicon heating and contact jumps, insulated energy control and spatial/time sensitivity are available via `cpu_package_cooldown.run_convergence(folder)`. Run `python -m examples.industrial_lpm.run --case cpu_package_cooldown --out runs/cpu_cooldown`. Model fields are peak and final temperature rises, not full transient field or measured thermal qualification.


### Abstract local equilibrium invariant exercise

`abstract_three_body_equilibrium` is an **academic dimensionless** short equilibrium-perturbation reference, separate from the legacy astrophysics preset. It uses the implicit midpoint method, an independent high-accuracy DOP853 comparator, analytic equilateral equilibrium and Jacobi invariant. Parameters are bounded, and the simulation fails if it leaves the local exercise. No real astronomical system, ephemerides, navigation, mission trajectory design, targeting, transfers, or controls are supported. The existing astrophysics API is untouched.

```bash
python -m examples.industrial_lpm.run --case abstract_three_body_equilibrium --profile smoke --out out/abstract_equilibrium --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The generic LPM coordinate slots contain dimensionless abstract triangle coordinates and a dimensionless time query, not meters; outputs are local perturbation components and velocities, not physical locations. Groups jointly identify mass-fraction and initial perturbation; all samples of a group stay together. The native archive preserves full time histories, provenance, and independent audits. The observed 16-design surrogate is rejected; numerical verification does not imply model approval.

### Gray angular phonon slab (preset refinement 33)

`gray_angular_phonon_slab` is a separate linearized gray angle-resolved Boltzmann RTA numerical benchmark. The legacy `crystal_phonon` scalar directional temperature advection/diffusion/relaxation preset (including compatibility Cv=1 and fixed midpoint equilibrium) and its prior FDM remain unchanged. The new slab evolves a population per Gauss-Legendre direction with relaxation to **its own weighted local equilibrium**, zero collision energy moment, fixed incoming black thermal reservoirs, limited transport SSPRK2 and symmetric exact relaxation. All dimensional angular fields, wall heat exchange and time steps are preserved. Independent analytical collisionless flight-front and separate exponential stationary characteristic solver provide mathematical controls; the latter tends to Fourier conductivity `Cv*vg^2*tau/3` as Kn decreases (boundary resistance remains). No full spectral, polarization, dispersive or material-calibrated model, no observed thermal qualification. LPM fields are only mean temperature deviation and dimensional net heat flux on conservative spatial blocks. Query's second axis encodes vg*t (metres), not a transverse physical direction. Run `python -m examples.industrial_lpm.run --case gray_angular_phonon_slab --out runs/gray_angular`; `gray_angular_phonon.run_convergence(folder)` runs native spatial, time, angular and independent limits.


### Heterogeneous 3D Darcy pressure reference

`heterogeneous_darcy3d` adds a distinct single-phase pressure-only, steady, cell-centered orthogonal finite-volume rock block with positive aligned diagonal permeability in SI units. Harmonic transmissibilities join different material cells, prescribed inlet/outlet gauge pressures act at x faces, and the other four faces are impermeable. Native archives contain pressure, mesh, permeability, volumetric source and signed face volume flow. Local/global mass and pressure work versus dissipation are checked independently from stored pressure, material and face fluxes. Uniform, aligned two-layer resistance and nonzero-source continuous manufactured controls provide analytic comparison. Existing scalar nondimensional `darcy_pressure_only_3d` preset is unchanged. No rotated tensors, field calibration, wells, transient storage or multiphase.

```bash
python -m examples.industrial_lpm.run --case heterogeneous_darcy3d --profile smoke --out out/darcy3d --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Grouped splits hold out joint geometry/permeability design combinations, not every marginal parameter. The field model predicts only gauge pressure; flux and work gates reconstruct it without clipping. The three-resolution study measures pressure error and physical mean transverse velocity, not the mesh-dependent sum of absolute face flows. The actual 16-design surrogate failed the declared tolerance and VeriPhysics; no deployment approval.

### Civil contained rack-row reduced ventilation (preset refinement 35)

`civil_rack_ventilation` is a separate finite-volume reduced ventilation network in plan: cold/hot aisle widths, three finite porous racks, blank filler panels, end bypass paths and distinct inlet/return slots, uniform full-height extrusion. Effective anisotropic Darcy–Forchheimer coefficients are illustrative, nonlinear face pressure loss is solved with conservative incompressible volume flow. Quasi-steady airflow drives transient conservative upwind air sensible heat with distributed rack power, supply temperature, advection-only return, diffusion at supply and adiabatic solid panels. No fan curves, thermal mass of rack electronics, buoyancy, turbulence, recirculation validation or measured data center temperature/PUE. The legacy `datacenter_airflow_2d` NS+energy high-Re contract and OpenFOAM buoyantSimpleFoam hint remain unchanged; **the reduced output is not a full CFD reference for that preset**. Full CFD would require a separate actual OpenFOAM case with a conforming/extruded geometry, porous rack resistance or measured fan curves, specified side/inlet/outlet pressure and thermal BCs, suitable turbulence and buoyancy models, wall treatment, observed mass/heat closure, mesh convergence and validation against measured airflow/temperature; no such run is claimed here. The new case has independent uniform nonlinear pressure-gradient/plug-temperature limit and mesh/time sensitivity via `civil_rack_ventilation.run_convergence(folder)`. Run `python -m examples.industrial_lpm.run --case civil_rack_ventilation --out runs/rack_ventilation`. LPM labels are u,v,gauge pressure, peak and end air temperature rises, not a time-resolved CFD field.


### Native OpenFOAM civil solid-rack thermal analogue

`civil_rack_room_openfoam` runs actual OpenFOAM v1912 `blockMesh`, `checkMesh`, and `buoyantBoussinesqSimpleFoam` on a three-dimensional multiblock laboratory domain with two solid warm racks, separate aisles and overhead bypass. The prescribed viscous fluid, low Reynolds number, beta=0 (forced convection only), and fixed rack surface temperature are deliberately **not real high-Re data-center air or RANS**. The original `datacenter_cfd_3d` API, its high-Re NS+energy declaration and solver hint remain untouched; no operational temperature rating, heat load measurement, buoyancy, turbulence or fan/PUE validation is implied.

The native runtime is mandatory and fail-closed. Tested version: Debian packages `openfoam_1912.200626-3+b1_amd64.deb` and `libopenfoam_1912.200626-3+b1_amd64.deb` (OpenFOAM 1912 patch 200626). Source packages and binaries are available from the official Debian pool. A compatible installed distribution can be used by setting PATH and its runtime environment. All dictionaries, mesh, native output, face phi and logs are retained. Native energy reconstructed from upwind temperature advection and orthogonal laminar conduction, including supply diffusive heat loss. An independent isothermal control is exact. The peak speed and peak pressure mesh checks remain failed at the measured resolution; no universal convergence claim.

```bash
python -m examples.industrial_lpm.run --case civil_rack_room_openfoam --profile smoke --out out/rack_room --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

LPM predicts cell-centered velocity, pressure and supply-relative temperature. It does not output the pressure-corrected native face phi; learned face balance is explicitly not run, not silently passed. Actual held-out VeriPhysics decision remains REJECT. Native CFD balance is not a certificate for model predictions.

### Civil server multi-component board/chassis and air lanes (preset refinement 37)

`server_multi_thermal` adds a distinct whole-server finite aligned 1U thermal reference: chassis plate, board plate, two CPU/two GPU/four RAM equivalent thermal sheets, four mounting pads, board/chassis gap, component contact, exposed board convection and variable air free height. Fixed conserved parallel lane volume flow, axial/lateral air thermal diffusion and conservative sensible heat with upstream air warming; CPU-heavy to GPU-heavy workload switch and cooldown. Actual component footprints and layers are spatially resolved, but equivalent component top-film area enhancement does not resolve fins, fan CFD, electronics junction structure or product rating. Legacy steady `datacenter_server_thermal` API unchanged. Different from prior single CPU stack, PCB conduction and whole-room airflow. A separate native full-airflow CFD run/calibration would be needed for actual fan curves, turbulence, pressure and measured hardware thermal performance. Independent uniform exact board/chassis two-node RC transient and plug-flow outlet heating controls, native mass/heat/volume/source audits, mesh/time studies via `server_multi_thermal.run_convergence(folder)`. Run `python -m examples.industrial_lpm.run --case server_multi_thermal --out runs/server_thermal`. LPM labels peak, workload-switch and cooldown-end rises only, no full transient qualification.


### Dimensionless synthetic passive-tracer sheet

`synthetic_passive_tracer_sheet` models only mathematical diffusion and linear removal of an abstract passive scalar in a synthetic sheet. It is not biological tissue, any real substance, drug, dose, clinical or toxicological model. The existing PDE preset and API remain unchanged. Generic geometry slots are dimensionless. Harmonic face conductance, backward Euler, constant abstract inlet, zero initial state, and three impermeable faces ensure a positive conservative reference; an independent homogeneous mixed-boundary Fourier solution uses exact cell averages and the zero-removal limit.

```bash
python -m examples.industrial_lpm.run --case synthetic_passive_tracer_sheet --profile smoke --out out/synthetic_tracer --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Joint geometry/material groups are disjoint. The full native time histories, diffusivity, signed face fluxes, removal and mass inventory remain archived, while LPM learns three declared spatial snapshots. Learned range and startup monotonicity are checked without clipping. Full learned PDE/inventory closure is not implied by the native verification; the observed model remains REJECT. No clinical or real-material conclusion.

### Visible glass microrod near-field (preset refinement 39)

`visible_glass_microrod` is a separate academic visible-light transparent glass-like circular microrod benchmark (wavelength450–700nm), fixed illumination and near-field disk only. The legacy normalized `em_cylinder_scattering` scalar TM preset has exact total-field Dirichlet boundary; its API is untouched. The new fitted triangular complex P1 FEM uses scalar axial E_z polarization, equal permeability and lossless dielectric, with finite outgoing Robin boundary for the scattered field. Independent separation-of-variables cylindrical transmission provides near-field reference; separate exact-Dirichlet control exposes artificial cavity sensitivity and may fail; an independently manufactured analytical Robin trace (normal derivative evaluated directly by the analytical angular series and checked at 24/32 modes; earlier finite-difference trace refinement failed its strict screen and is retained) supplies a distinct nonhomogeneous mesh control, and radius variation tests outer-boundary approximation. Rejected study arrays are archival-only, never admitted to campaign training. Actual weak complex residual, imaginary identity and normalized total lossless contour flux are archived; these are numerical checks only, not material/experimental qualification. No full vector, dispersive or polarization-coupled optics. No far-field data. Run `python -m examples.industrial_lpm.run --case visible_glass_microrod --out runs/visible_glass`; `visible_glass_microrod.run_convergence(folder)` runs separate mesh/boundary controls. Model labels normalized complex electric field and intensity on actual near-field points.


### Civil low-frequency round AC conductor

`civil_round_ac_conductor` is a separate axisymmetric finite-volume reference for an ordinary low-frequency isolated long cylindrical metal conductor. RMS complex phasor convention exp(+iωt), prescribed total RMS current, regularity at the axis, annular volumes and radial face fluxes. It calculates the internal current density, Joule loss and magnetic field; validates the current integral, radial Maxwell equation, surface Ampère law, complex power, conductivity and independent analytical modified-Bessel annular averages and internal impedance. Resistance and reactance are Ω/m; Joule loss W/m or W/m³ as labeled. Existing `em_skin_effect` slab/vector-potential preset and lab alias retain their APIs, with no duplicate campaign. No external inductance, proximity, thermal cable rating, RF/pulse or defense application.

```bash
python -m examples.industrial_lpm.run --case civil_round_ac_conductor --profile smoke --out out/civil_conductor --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The native radial query line and cylindrical exterior describe the axisymmetric geometry, not a 3D FEM. Native raw E/J/H phasor, surface field, annular areas and flux/loss data are preserved. Learned RMS current and Joule consistency gates use unmodified predictions; the measured model did not beat the baseline and remains REJECT. Numerical comparison is not a cable qualification.

### Abstract rectangular Laplacian eigenproblem (preset refinement 41)

`abstract_rectangular_eigenvalues` is a purely mathematical, dimensionless homogeneous Dirichlet rectangle eigensystem. The legacy `em_tm_cavity` and its alias are unchanged and not validated by this case; the new problem has no physical frequency conversion, driven source, electromagnetic device, equipment or application. The numerical P1 generalized sparse eigensolver computes the first six eigenpairs and independently compares analytic sine products/eigenvalues and separable finite-difference eigenvalues. Fundamental sign is fixed by positive integral. The second/third pair is represented by rotation-invariant density and principal subspace angle, including degenerate square geometry. `height_scale` simply varies the mathematical domain within base geometry groups; no physical operation. LPM labels normalized fundamental, sorted first-three eigenvalues and second/third pair density; generic coordinate field names `*_m` contain dimensionless coordinates in this case. Run `python -m examples.industrial_lpm.run --case abstract_rectangular_eigenvalues --out runs/abstract_eigen`; `abstract_rectangular_eigenvalues.run_convergence(folder)` evaluates square and nonsquare mesh refinement. Numerical mathematics only.


### Abstract mathematical mixed-boundary weak integral

`abstract_weak_integral_elliptic` is a purely dimensionless scalar elliptic Galerkin exercise, distinct from the prior rectangular eigenproblem and from the legacy Maxwell integral preset. No physical conversion, electromagnetic fields, frequencies, applied equipment or use. On an abstract rectangle the mathematical equation is minus the scalar Laplacian plus linear reaction equals a manufactured source, zero scalar on vertical boundaries and manufactured nonzero normal derivative on horizontal boundaries. P1 finite elements assemble volume and Neumann terms by quadrature. Independent higher-order continuous triangular quadrature checks the L2/H1 field errors; analytic integrated Dirichlet reaction, energy, global balance and measure are also checked.

```bash
python -m examples.industrial_lpm.run --case abstract_weak_integral_elliptic --profile smoke --out out/weak_integral --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Native data retain nodes, triangles, boundary tags, scalar, volume/natural loads and Dirichlet reactions. Coordinates are dimensionless, z=0 is display embedding. The model's unmodified nodal scalar is assessed with known assembled weak operators and boundary values, not hidden native labels. The measured surrogate remains rejected; numerical verification of the reference does not validate the original Maxwell preset.

### Classroom two-layer scalar weak reference

`low_voltage_layered_dielectric` complements the legacy `em_two_dielectric_capacitor` / lab_em alias without modifying its API or claiming validation of its integral residual implementation. Static <=1 V teaching domain with normalized geometric coordinates, fitted dielectric interface, analytic prescribed side values and independently exact layerwise linear field, continuous normalized flux and weak energy identity. A separate mathematical manufactured nonzero volume-source exercise studies spatial order; excluded from training. No real device geometry, charge/energy conversion, high voltage, breakdown, storage/rating or differential preset equivalence. Run `python -m examples.industrial_lpm.run --case low_voltage_layered_dielectric` with the documented grouped campaign flags.


### Static classroom differential layered scalar

`classroom_dielectric_differential` is a distinct <=1 V normalized classroom scalar finite-volume reference, not fabricated capacitor geometry or applied device. Orthogonal cell centers and nonaligned material interface use exactly integrated reciprocal relative-permittivity resistance along the x links and transverse area averaging. A source-free analytic piecewise-linear limit is exact even on unfitted grids; a small dimensionless manufactured mathematical perturbation and exactly integrated split-cell forcing exercise nontrivial 2D convergence. Normalized flux balance and algebraic quadratic identity have no physical energy/charge conversion. The actual legacy differential/integral APIs remain unchanged, and this is not an RF, pulse, breakdown, storage or optimization tool.

```bash
python -m examples.industrial_lpm.run --case classroom_dielectric_differential --profile smoke --out out/classroom_differential --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

The stored geometry and PLY are normalized, not SI meters. Native materials, exact series link transmissibilities, mathematical source, voltage and signed face fluxes are retained. Predicted cell values are assessed without clipping, including the linked-interface flux comparison, which is not a pointwise reconstructed interface value when forcing varies. The actual heldout model remains REJECT.

### Static classroom scalar wire reference

`classroom_static_wire` complements the legacy `em_wire_az` and laboratory alias while leaving their square-domain API/gauge untouched. Separate DC <=0.5 A ordinary classroom numerical circular cross section, uniform prescribed source and homogeneous nonmagnetic medium. A_z=0 at circular numerical boundary, unlike legacy gauge A_z=0 at conductor radius. P1 fitted polygon mesh, dimensional A_z Wb/m and coordinates m, normalized scalar weak solve, independent Ampere formula, direct polygon gradient circulation distinct from assembled reaction, polygon area error and mesh convergence. No AC skin effect (see distinct prior reference), RF, pulsed fields, actuator or equipment design, current/thermal rating. Use the documented grouped LPM flags with `--case classroom_static_wire`.


### Stationary slot-ventilated heat-flux enclosure

`civil_enclosure_exchange` uses actual OpenFOAM v1912 blockMesh, checkMesh and buoyantBoussinesqSimpleFoam on a stationary rectangular enclosure with prescribed opposed lower/upper slots and a bottom fixed heat-flux panel. The controlled highly viscous laminar fluid, beta=0 and constant properties are not high-Re air/RANS, a real fan curve, rotor, blade, propulsion or rating; the legacy rotating-frame preset remains untouched. Distinct from the solid-rack and server cases, this experiment imposes heat flux rather than a fixed warm obstacle temperature. Shared OpenFOAM ASCII orthogonal-mesh parser retains previous patch defaults.

Native thermal field T solves supply-relative temperature directly (affine invariance at beta=0), ensuring the exact zero-heat limit without subtraction cancellation. Reconstruct absolute T separately. A first under-relaxed high-resolution thermal solve failed conservation; the decoupled temperature is now solved without under-relaxation using PBiCGStab/DILU, verified under the same original conservation thresholds. Actual prior failure artifacts retained. Independent prescribed heat, inlet flow and volume controls, zero-heat and half-heat linearity, solver-iteration and mesh sensitivity are recorded. Peak speed/pressure mesh sensitivity remain above 5%, not silently passed. Native runtime mandatory and fail-closed; tested Debian OpenFOAM 1912.200626-3+b1.

```bash
python -m examples.industrial_lpm.run --case civil_enclosure_exchange --profile smoke --out out/civil_enclosure --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Full native dictionaries, mesh, fields, boundary phi and solver logs saved. Grouped model predicts cell-centered fields; it lacks the actual pressure-corrected face fluxes, so learned mass/momentum/energy verification remains not run. The observed locked model is rejected.

### Stationary civil furnace thermal-load reference

`civil_furnace_thermal_load` complements the legacy combustion-zone NS+energy preset without changing its API or validating its CFD/combustion. Prescribed low electrical heating power, fixed divergence-free gas recirculation, finite conducting metal load, effective local convection/gray exchange and wall loss, transient full 2D FV per unit depth. No flame, fuel chemistry, burner design, radiative transfer equation, resolved velocity or process calibration. Initial high-power preflight exceeded the declared sensible temperature validity range and was rejected before any training design or split; low-power domain selected separately. Independent insulated heating energy and uniform-medium cosine diffusion control plus spatial/time comparisons. Peak/final deviation targets cannot reconstruct full transient conservation and receive only output-domain gates; actual native energy and load balance independently archived. Use grouped campaign flags with `--case civil_furnace_thermal_load`.


### Civil low-amplitude audible room harmonic scalar pressure

`civil_room_acoustic_pressure` studies steady frequency-domain RMS pressure in a generic civilian rectangular room with illustrative smooth mathematical forcing, passive wall admittance and bulk dissipation. Frequency is bounded to the low audible range and pressure to <=0.1 Pa RMS; no generated audio, real loudspeaker, actual material or reverberation-time prediction, detection, shock, sonar, targeting, defense or optimization. Distinct from NDT pulse propagation and from the legacy homogeneous Dirichlet scalar Helmholtz preset, which is unchanged and not validated here.

The orthogonal 3D complex FV method reconstructs Robin wall face pressure and flux, independently balances complex work and nonnegative bulk/wall passive dissipation. Rigid-wall cosine manufactured solution and linear source response provide independent analytical checks. No transient reverberation or experimental claim is made.

```bash
python -m examples.industrial_lpm.run --case civil_room_acoustic_pressure --profile smoke --out out/room_pressure --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Native archive preserves complex pressure, wall/face data and source; the model learns real and imaginary pressure only. Reconstructed flux and passive work gates use unmodified predictions and known coefficients. The observed model remains rejected, without locked tuning.

### Synthetic academic Heston correlated PDE

`academic_heston_pde` complements the legacy `heston_pde_2d` without changing its API or validating its Smax derivative condition. Normalized log-coordinate European call, Feller-satisfied synthetic parameters, variance zero degenerate drift, vmax reflected ghost and explicitly different truncated asymptotic Dirichlet x sides. CN/Rannacher, centered mixed term with one-sided drift when centered axial rates become negative; no unconditional positivity. Initial pure-central deterministic-limit preflight violated its bound and was retained before any campaign. Independent characteristic inversion at interior points, deterministic integrated-variance/Black–Scholes control, space/time/domain sensitivity. Raw all times and native axes, 41x21 deterministic mid/final snapshots; group identifiers refer to coefficient/truncation domain, not physical CAD. Interior and bounds separately gated; no learned full PDE claim. Synthetic mathematical exercise only — no market data, investing recommendations or transactions. Use group campaign flags with `--case academic_heston_pde`.


### Civil electric solid furnace chamber warmup/cooldown

`civil_electric_furnace_shell` is a separate actual 3D active-solid FV reference: enclosed rectangular refractory/insulation/casing, distinct front door liner and insulation, and an idealized suspended metal sample. No gas CFD, combustion, burners, material wear, phase transformation or actual heat-treatment qualification. The illustrative campaign represents modest low-temperature warmup/cooldown, not a qualified thermal-metallurgical process. Legacy steady furnace API untouched; different from gas/load zone and refractory-life cases.

Implicit conduction couples all active solid cells. Prescribed electrical power enters an ideal zero-capacitance diffuse radiant exchange node and conservative nonlinear radiation/half-cell surface resistance distributes it to all cavity-facing surfaces, including the sample. This is not a ray-traced or measured view-factor model. Outer convection/radiation is evaluated using nonlinear surface/half-cell consistency. Surface fluxes are lagged in time; exact source event integral, native local/global energy, radiation-node balance and independent surface laws are checked. Independent insulated homogeneous box cosine decay and insulated input/uniform controls are included. Mesh-sensitive ambient loss and door peak remain failed at the tested resolution.

```bash
python -m examples.industrial_lpm.run --case civil_electric_furnace_shell --profile smoke --out out/electric_shell --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 1729 --batch-designs 2
```

Native archive contains actual geometry, material tags/capacities, initial face geometry, all thermal histories, electrical input and inner/outer surface exchange. The model predicts three temperature-rise snapshots only, so learned full transient and surface flux balance is explicitly not run. The actual measured model remains REJECT; independent numerical verification of native labels is not deployment approval.

### Rank-one exponential Fredholm mathematical reference

`fredholm_separable_exp` complements the existing `integral_fredholm_separable_exp` without changing its API/kernel/source semantics; exact legacy (u=e^x), (f=e^x-\lambda x) recovered at amplitude=exponent=1, zero perturbation. Native weighted symmetric Nyström matrix solved numerically, independent analytic exponential moment, rank-one condition and continuous residual, Gauss/trapezoidal quadrature study. Separate source perturbation reveals near-singularity amplification; continuous lambda=3 rejected regardless of numerical quadrature (compatibility does not establish uniqueness), condition >1e4 rejected before discretization. Raw rejected study cases retained. Actual varied mathematical interval [0,L], legacy L=1; continuous singular λ=3/L³. Coefficient groups correspond to different intervals, not CAD. Fixed-interval first dataset attempt was rejected for identical geometry IDs before training and retained; no artificial geometry metadata. Learned integral residual computed independently by Simpson quadrature on unmodified predicted values. Use documented grouped flags with `--case fredholm_separable_exp`.


### Constant-kernel Fredholm mathematical benchmark

`fredholm_unit_exp` complements legacy `integral_fredholm_unit_exp` without changing the API, equation or source. Kernel K=1 on mathematical [0,L], exact exponential at L=1 and default parameters. True varied intervals and constant-source perturbations expose amplification 1/(1-lambda L); reject continuous singularity independent of quadrature. Native weighted symmetric Nyström solve with Gauss, midpoint and trapezoid rules; independent adaptive integral in tests, high-order continuous residual, exact exponential-plus-constant and learned Simpson/constant-shift checks. No physical geometry. Run the usual grouped LPM flags and `--case fredholm_unit_exp`; native accuracy does not approve a learned model.

### Weakly singular logarithmic Fredholm mathematical reference

`log_fredholm_product_integration` complements the existing `integral_log_kernel_linear` without changing its API/kernel/source or diagonal handler. Actual log|x-s| kernel on [0,L], legacy L=1 linear manufactured field, quadratic extension for nontrivial spatial order. P1 product integration analytically integrates each logarithmic cell including self-cell/endpoint contributions (no epsilon, diagonal point substitution or dropped cell). Independent adaptive weighted log quadrature on native/learned interpolants, exact polynomial source comparison, convergence and finite matrix condition diagnostics. The varying mathematical interval separates groups legitimately, not CAD. No continuous operator spectral certification. Use grouped flags with `--case log_fredholm_product_integration`.


### Causal Volterra mathematical benchmark

`volterra_unit_exp` complements unchanged legacy `integral_volterra_unit_exp` (f=1, lambda=1, L=1). Actual causal composite trapezoid Nyström march in O(N), prefix ledger, independent manufactured exponential and delayed continuous ramp; zero/negative lambda, initial value, refinement and no-future influence. Learned integral residual uses samples up to each query; native independent Simpson residual is a separate accuracy check rather than a causal integration implementation. Actual varying mathematical interval, not physical geometry. Use grouped LPM flags and `--case volterra_unit_exp`; native labels do not grant surrogate approval.

### Isolated dimensionless two-mass Hamiltonian

`abstract_two_body_hamiltonian` is an independent purely mathematical natural periodic two-point-mass exercise; existing dimensional astrophysics preset and its API left unchanged, not validated. Positive abstract masses sum to one, fixed coupling one, zero barycenter, bounded noncollision ellipse. Native velocity-Verlet symplectic stepping and independent bracketed analytical mathematical ellipse, total energy/angular/linear momentum and barycenter, temporal sensitivity. Actual mathematical time intervals group parameter settings, not physical CAD; fields and coordinates dimensionless, no real-unit conversion. No navigation, propulsion, control, optimization, operational or equipment application. Use the grouped research flags with `--case abstract_two_body_hamiltonian`.


### Academic Lane–Emden mathematical benchmark

`academic_lane_emden` complements the unchanged legacy `lane_emden_polytrope`. Dimensionless regular centre with theta(0)=1, phi(0)=0, series through x^6, native RK4 mass-integral system, first zero event via Hermite bracket; independent DOP853 theta/phi formulation and exact n=0,1,5. Interior-only grouped LPM uses prescribed interval endpoints before simulation; first-zero study separated to prevent geometry leakage. No exterior labels, dimensional stellar or engineering calculations. Independent learned integral identities, centre, theta bounds and monotonicity; native consistency does not approve surrogate. Use grouped flags with `--case academic_lane_emden`.


### Academic harmonic Dirichlet rectangle

`academic_harmonic_rectangle` complements unchanged legacy `laplace_2d` (homogeneous zero Dirichlet unit square, zero exact). Nonzero supplementary dimensionless rectangle with two separated harmonic sine/sinh modes and affine background, prescribed all boundary values. Actual sparse anisotropic five-point FDM, independent separated exact solution, discrete conservative edge flux and Green identity, maximum principle and mesh convergence. Zero/affine controls; no time variable. Mathematical geometry only, not a physical device or field validation. Use grouped flags with `--case academic_harmonic_rectangle`; native consistency does not approve surrogate.


### Civilian 3D lid-driven cavity (native OpenFOAM)

`civil_cavity_openfoam` complements the unchanged `lid_driven_cavity_3d` preset and arena alias. Actual `icoFoam` v1912, wall no-slip except uniformly moving top, laminar transient, three-dimensional orthogonal hexahedra; pressure gauge mean removed in target only. Native dictionaries, mesh, velocity/pressure and actual PISO flux at half/final time archived. Spatial/temporal study with independent published cubic Re100 steady extrema (Table 5, Lo and Wong, https://www.sciencedirect.com/science/article/pii/S1877750316301491#page=24); do not compare transient to steady if steady screen fails. No 2D Ghia benchmark masquerading as 3D. Geometry groups actual box dimensions. Learned centre values lack face flux/wall data; only explicitly recorded symmetry, volume-mean and pressure gauge evaluated. Native numerical accuracy does not establish surrogate approval. Run grouped LPM flags with `--case civil_cavity_openfoam`; requires real OpenFOAM on PATH.


### Civil static material coupon elasticity

`civil_static_elasticity_coupon` supplements unchanged `linear_elasticity_3d` vector traction API with a fixed-base, uniformly compressed rectangular civil laboratory coupon. Native Q1 hexahedra eight-point Gauss integration, strain/stress and reactions, independent Lamé constitutive check, force/moment/energy, zero load and exact ν=0 affine solution. Nonzero Poisson with clamped base is not assumed uniform uniaxial. Mesh sensitivity and grouped heldout LPM. No buckling/plasticity/fracture/structural certification or aircraft/equipment application. Use `--case civil_static_elasticity_coupon`.


### Civil L-shaped shelf support (3D static elasticity)

`civil_shelf_bracket` complements unchanged `linear_elasticity_3d_industry` with a nonconvex shelf support, distinct from the axial coupon. Native conforming full-integration 8-node Q1 hexahedra using the verified coupon element operators, actual prescribed fixed mounting face and downward free-arm distributed traction. Independent force/moment and Lamé energy, affine multiaxial patch test on same geometry, zero-load control and four mesh levels. Full native strain/stress/reaction, applied loads and node connectivity; exact OpenSCAD block-union geometry (mm source), actual boundary OBJ (m). Models predict nodal displacements only; weak mechanics reconstructed from their unmodified values. No calibrated material, contact/bolts, failure load or structural certification; sharp re-entrant corner peak stress may be mesh-dependent. Use grouped LPM flags with `--case civil_shelf_bracket`.


### Civil unnotched diffuse tensile material coupon

`civil_phasefield_tensile_coupon` supplements unchanged `material_fracture_2d` with native 2D plane-strain P1 staggered AT2, fixed bottom, top vertical displacement and free sides/zero phase flux. Small prescribed strain, synthetic homogeneous material, total elastic energy driving history (no tensile/compressive split), residual stiffness 1e-8. Independent homogeneous nu=0 exact diffuse damage/elasticity and zero control, force/energy/phase residual/history, mesh and load increment sensitivity. Not a sharp crack propagation, fracture toughness calibration or structural qualification. Learned final snapshot has only instantaneous driving proxy, not inferred histories. Use grouped flags with `--case civil_phasefield_tensile_coupon`.

Initial wider strain campaign [.00025,.00045] failed native staggered iteration limit and, with increased iteration budget but unchanged tolerance, damage bound >1. No clipping. Restricted [.00025,.00035] campaign predeclared before training/split; scope excludes higher-strain localization. Both rejected native attempts retained in experimental evidence.


### Academic normalized spherical NFW radial Poisson

`academic_nfw_radial` complements the legacy `nfw_dark_matter_potential` without changing its Cartesian-domain/regularized-source contract. Distinct mathematical spherical finite-volume radial reduction on [0,R], Gauss shell mass quadrature, conservative radial flux and discrete source-work identity, analytic NFW potential/mass/gradient and independent adaptive source integral. The unregularized 1/r density cusp is integrable; no evaluation of point density at exactly zero. Potential finite and one-sided radial derivative nonzero, so exact central vector gradient undefined. Outer Dirichlet gauge corresponds to the infinite NFW potential rather than a finite truncated mass. Native shell geometry, field and flux archives, domain/mesh sensitivity and grouped model. No actual halo inference or Cartesian validation. Use grouped flags with `--case academic_nfw_radial`.


### Academic periodic Taylor–Green vortex

`academic_periodic_taylor_green` complements unchanged `ns_incompressible_2d` parabolic inlet/no-slip/outlet dp/dn=0; periodic dimensionless chart has no walls or inlet/outlet. Native conservative Arakawa vorticity/streamfunction FDM, RK4, second-order discrete pressure Poisson with zero-mean gauge, independent exact continuum and semidiscrete mode decay, divergence/mean/circulation/enstrophy, mesh and time studies. Single-mode vorticity advection cancels; separate nonparallel bracket invariant test, no turbulent or open-boundary validation. Final snapshot learned gates cannot approve a complete transient. Use `--case academic_periodic_taylor_green`.


### Abstract mathematical bistable reaction diffusion

`abstract_bistable_diffusion` is a pure dimensionless Allen–Cahn polynomial reaction-diffusion numerical benchmark, complementary to the unchanged `opinion_dynamics_2d` legacy equation. It does not model actual people, population dynamics, social influence or political behavior. Compatible cosine initial field, homogeneous Neumann boundaries, bounded explicit SSPRK2 finite-volume flux. Reaction changes total scalar integral, so verify source balance rather than conservation of u alone. Pure diffusion cosine and spatially homogeneous reaction exact limits; nonlinear mesh/time sensitivity, complete time history, energy/flux/source ledger and snapshot-only learned checks. Grid is a normalized mathematical rectangle, not geography. Use grouped flags with `--case abstract_bistable_diffusion`.


### Civil anisotropic electronic board workload switching

`civil_pcb_transient_sheet` complements unchanged `pcb_thermal` steady anisotropic template, distinct from resolved 3D package/junction steady reference and whole-server cabinet. Conservative thickness-averaged 2D anisotropic sheet FV/backward Euler, two finite rectangular power footprints with exact intersection, workloads switch then cool down, prescribed top/bottom ambient films and insulated edges. Physical plate context faces, not through-thickness or junction fields; no k_z resolution, detailed vias, CFD or safe rated temperature. Independent uniform RC and cosine decay, full source/temperature histories and local/global energy audit. Surrogate has peak, switch and final rises only; checks bounds and final storage upper bound, not full transient balance. Use `--case civil_pcb_transient_sheet`.


### Civil circular straight water pipe (native OpenFOAM)

`civil_circular_pipe_openfoam` complements unchanged `pipe_flow_3d`. True circular five-block O-grid with arcs, actual `icoFoam` v1912 low-Re ordinary water transient to developed parabolic inlet, mean velocity convention Re=2RUmean/nu, outlet fixed gauge pressure and zero-gradient velocity, no-slip wall. Legacy `Umax` description vs doubled inlet and dp/dn=0 outlet are not changed or claimed validated; fixed outlet pressure permits the independent Hagen–Poiseuille gradient. Actual meshed arc facets, full mesh connectivity, native PISO face flux/half-final fields, prescribed boundary values, pressure converted to Pa, exact cylinder SCAD mm and actual mesh OBJ m, config/logs archived. Separate mesh/time/long-duration study, analytical developed velocity and Q/pressure gradient. Learned cell-center section flux estimates are not face flux/wall checks. No fittings, water hammer, industrial qualification. Use grouped flags with `--case civil_circular_pipe_openfoam`; requires real OpenFOAM.


### Abstract mathematical two-state exchange and sink

`abstract_two_compartment_transfer` is a separate purely dimensionless mathematical linear ODE exercise, not a dimensional clinical model; legacy `pk_two_compartment` API remains unchanged and unvalidated by this case. Native RK4, independent augmented matrix exponential, normalized initial total one, two positive abstract states and cumulative sink, integrated equations and nonnegative/monotone invariants; closed exchange and one-state limits, time convergence and synthetic coefficient sensitivity. No medicines, dosing, clinical or physical interpretation, no dimensional conversion or human data. Actual abstract time interval geometry only. Use `--case abstract_two_compartment_transfer`; learned results do not inherit native approval.


### Civil plane-strain section with circular opening

`civil_plane_strain_hole` complements unchanged legacy `plane_strain_2d` (including BC/API conventions) with an actual native mapped Q4 plane-strain section per unit out-of-plane thickness. Conforming annular rectangular-to-circular mesh; fixed left edge, horizontal distributed traction right edge, top/bottom/hole traction-free. Epsilon_zz=0, sigma_zz=lambda*(epsilon_xx+epsilon_yy); independent energy, force/moment and affine multiaxial patch test on same geometry. Mesh/parameter sensitivity and zero-load control. Exact 2D OpenSCAD rectangle-minus-circle source (mm), native planar OBJ and full quad connectivity, Gauss strain/stress incl sigma_zz, loads/reactions, config/log. Predicted in-plane nodal displacements only; weak mechanics reconstructed from learned values. No material failure or safety certification; use grouped flags with `--case civil_plane_strain_hole`.


### Civil thin tapered tensile coupon (plane stress)

`civil_plane_stress_tapered_coupon` supplements unchanged `plane_stress_2d` vertical traction-map API: actual tapered thin civil material specimen, fixed bottom, vertical distributed top traction, traction-free sides, known thickness. Reuses shared mapped Q4 operator extracted without changing earlier plane-strain hole solver. Plane stress sigma_zz=0 and reconstructed epsilon_zz, independently full 3D Lamé constitutive audit, affine patch/rectangular nu=0 and thickness scaling. Native midplane mesh OBJ and exact discretized outline SCAD; in-plane displacement LPM, not directly learned stress, plasticity, fracture, failure or qualification. Use `--case civil_plane_stress_tapered_coupon`.


### Academic mixed-boundary manufactured Poisson rectangle

`academic_poisson_mixed` is one complementary reference for the Poisson family (`pde:poisson_2d`, `manufactured:fdm_poisson_2d`, `crossframework:poisson`, `arena:poisson_2d`, `dataset_case:poisson_2d`, `pinn_validation:poisson_2d`), not six datasets. Existing FDM/MMS/dataset and validation convention is −Δu=f; compiler `source_fn`/arena/crossframework use Δu=f; sign conversion explicit, legacy APIs unchanged. Native dimensionless rectangular FV with two manufactured modes and quadratic/linear lift, x Dirichlet and y prescribed outward diffusive flux (nonzero upper Neumann). All-Dirichlet unit-square sine is independent compatibility control, not duplicate training case. Integrated source, signed face flux, energy identity, mesh and source/domain sensitivity. Learn cell centres only, so reconstructed learned flux is conditional on given native BCs; no predicted boundary trace claim. No physical CAD. Use grouped flags with `--case academic_poisson_mixed`.


### Abstract linear scalar diffusion and decay

`abstract_linear_reaction_diffusion` complements unchanged `reaction_diffusion_2d` zero Dirichlet sine unit-square template; reproduces one-mode legacy exact control, adds variable mathematical rectangles and optional small second harmonic. Actual conservative CN nodal diffusion/first-order decay, independent separated continuum and semidiscrete mode, cumulative boundary flux and sink accounting, local equation, bounds and monotone total, mesh/time convergence. Distinct from nonlinear bistable diffusion; purely harmless dimensionless mathematics, no chemical synthesis, clinical context or real physical geometry. Learned half/final snapshots only; no full transient residual claim. Use `--case abstract_linear_reaction_diffusion`.

### Civil refractory lining thermal bridges

`--case civil_lining_thermal_bridges` runs steady conservative 2D unit-depth conduction through three layers with staggered joints, material-aligned FV grid, fixed hot/cold face temperatures and insulated sides. Separate 1D layered resistance control, full flux/dissipation and mesh convergence. CAD is a unit-depth extrusion for context only. No degradation, radiation, temperature-dependent properties or field calibration. Legacy `refractory_lining` unchanged.


### Civil stationary annular torsion coupon

`civil_static_annular_torsion` supplements unchanged `rotary_coupling_torsion` three-component traction map and free bore with actual mapped 3D annular Q1 finite elements, small static torque/axial tension and fixed base. Consistent face traction normalized by actual faceted section area and polar integral, independent circular Saint-Venant comparison, full Lamé constitutive, force/moment/energy and mesh sensitivity. Pure torsion and nu=0 combined controls separate from clamped nonzero-Poisson axial response. Actual mesh-matched SCAD/OBJ and native fields. Ordinary civil laboratory coupon only, no dynamics, joints/contact, fatigue, failure, machinery rating or propulsion. Use `--case civil_static_annular_torsion`.

### Bounded planar annular mathematical scalar exercise

`--case academic_annular_harmonic` is a separate pure dimensionless 2D Laplace Dirichlet exercise on a bounded annulus with periodic angular identification, Fourier boundary values and log-polar finite volumes. No physical potential, exterior domain, motions, forces, trajectory, or operational validation. In the preset audit the existing `satellite_j2_perturbation` remains out of scope, untouched and NOT validated; this is not an alias or numerical reference for that preset.


### Abstract bounded weak-parameter scalar quadrature

`abstract_bounded_weak_parameter_integral` is independent purely dimensionless bounded mathematical Taylor-remainder exercise, not a geodesic or physical weak-field solution; legacy astrophysical `schwarzschild_light_bending_weak_field` is untouched and not validated or aliased. Native composite midpoint Simpson cumulative scalar quadrature, independent exact asinh and Taylor theorem lower/upper remainder bounds, prefix and mesh quadrature accuracy, parameter-zero exact control. No physical constants, ray/trajectory/angle/aiming/operational mapping. Abstract interval only. Use `--case abstract_bounded_weak_parameter_integral`; learned outputs assessed as mathematical scalars only.

### Academic normalized thin-disc radial quadrature

`--case academic_disk_radial` integrates the conservative transformed radial source with log-radius midpoint cells and derives normalized thermal scalar. Independent exact zero-inner-flux SS73 profile is the canonical limit; synthetic boundary lifts and source scales are mathematical extensions, not calibrated disk regimes. Separate exact luminosity integral and grid/domain sensitivity. Nested mathematical radial-domain groups are not independent physical disks. Legacy unchanged; no physical dynamics, vertical structure or operational design.


### Pure abstract three-state mathematical bilinear exchange

`abstract_three_state_bilinear_exchange` is separate synthetic dimensionless nonlinear mathematical ODE, legacy clinical/epidemiological `sir_epidemic` untouched and unvalidated. Native positivity-preserving SSPRK3, independent adaptive DOP853 and analytic zero-interaction/zero-conversion controls, total, bounds, monotone states, integrated equations and log identity. Actual mathematical time intervals only; no pathogen, disease, disease-specific rates, human data, transmission optimization, forecasts, clinical or public health interpretation. Use `--case abstract_three_state_bilinear_exchange`; learned mathematical outputs do not inherit native approval.

### Bounded textbook mathematical Riemann conservation-law profile

`--case academic_riemann_conservation` is a separate normalized 1D mathematical initial-value exercise, conservative first-order FV without positivity clipping, independent legacy exact analytic profile, prescribed boundary flux balance and grid/time sensitivity. Query labels are final cell averages only, not a learned trajectory. The existing Sod academic API is unchanged. No real apparatus, blast, detonation, explosives, propulsion, or operational application is validated.

### Civil steady volumetrically heated solid with a service opening

`--case civil_solid_heat_opening` solves real 3D steady solid conduction on active hexahedral finite volumes with a rectangular service opening, uniform volume heat, fixed temperature at both z faces, exterior insulated side faces and linear inner Robin exchange. Actual CAD and active grid; independent uniform no-opening slab and source/flux/dissipation checks. Illustrative constant materials, no radiation, flow, time integration or qualification; legacy unchanged.

### Civil thin thermoelastic coupon (preset #82)

`civil_thermoelastic_coupon` complements unchanged `thermoelasticity_2d` plane-stress thermal eigenstrain and steady conduction. The mapped thin civil specimen has prescribed end temperature rise, insulated sides, cold-end mechanical clamp and otherwise free traction. Native conductivity and full quadrature Q4 stiffness, actual midplane mesh/outline CAD, one-way small-strain thermoelasticity. Independent rectangular linear heat and uniform free/fixed expansion controls; global mesh sensitivity only, no corner stress qualification, plasticity or experimental calibration. Use `--case civil_thermoelastic_coupon`.

### Civil low-service water plumbing elastic ring

`--case civil_water_pipe_elastic_ring` is a separate bounded low-service civilian water plumbing static plane-strain elastic section using native Q4 finite elements and actual circular CAD context. Illustrative material, independent analytic displacement/stress, weak force, reaction, energy and mesh checks. No rating, failure, high-pressure equipment or optimization. Existing `thick_walled_cylinder_lame` and `cilindro_lame` contain broader high-pressure scope and are excluded, untouched and NOT validated; no alias or operational mapping.

### Civil grooved annular coupon (preset #84 complement)

`civil_grooved_annular_coupon` is a separate generic unpressurized civil material laboratory geometry: three broad rounded circumferential bore reliefs, low static axial tensile traction, smooth annulus independent analytic control, actual native axisymmetric Q4 meridian and revolved CAD. It does not model helical threads, mating contact, proprietary TC50 profile, make-up or operating performance, and leaves `threaded_coupling_tc50_box` and its external mesh/traction interface unchanged and unvalidated. Distinct from unthreaded drill tool-joint and ring pressure/torsion studies. Use `--case civil_grooved_annular_coupon`.

For this complementary coupon only, `pressure_pa` is the inherited constitutive helper's parameter name for uniform axial tensile surface traction in Pa, **not** fluid pressure. The campaign uses 12×72 Q4 meridians and fixed stride-13 surface context from complete exported geometry; the exact full native mesh is retained. No operational connection rating.

### Civil solid necked tensile material coupon

`--case civil_solid_necked_coupon` solves a separate ordinary civil solid material laboratory tensile specimen with one broad smooth external neck, actual axisymmetric meridian Q4 and revolved surface CAD context. No bore, actual thread, proprietary connection, contact, fluid pressure, failure, rating or optimization. Original `threaded_coupling_tc50_pin` is unchanged and NOT validated, no alias or mapping. Exact smooth cylinder limit, force/energy/constitutive replay and mesh convergence.

### Civil stepped solid transient volumetric heat pulse

`--case civil_stepped_transient_solid` is real 3D transient solid conduction on a conforming active hexahedral mesh with stepped shape, localized volumetric source pulse, cooldown and exterior linear Robin exchange. Actual CAD, full native history, per-step energy, independent uniform insulated and analytic sinusoidal slab controls. Surrogate predicts final/peak/time-integral fields; integrated heat balance can be reconstructed, but no learned full trajectory. No field qualification, radiation, contact or flow; legacy unchanged.

### Civil biaxial stress invariant coupon (preset #88)

`civil_biaxial_stress_invariant` complements unchanged `von_mises_2d` derived-output plane-stress API. Actual thin perforated civil material coupon, self-equilibrated biaxial and shear outer tractions, free opening, 3 rigid modes removed. Reuses mapped Q4 and plane-stress constitutive operators. Independent 3D eigenvalue/deviatoric invariant, exact homogeneous rectangle mixed, equibiaxial and pure-shear controls; actual CAD/mesh and recovered nodal invariant, all stresses illustrative static linear elastic. No yield, fracture, rating or calibration. Use `--case civil_biaxial_stress_invariant`.

### Pure mathematical 3D scalar wave calibration box

`--case academic_wave_calibration_box` is a bounded dimensionless scalar Dirichlet wave benchmark, synthetic separated modes and explicit initial scalar and velocity, zero initial control, independent continuum/semidiscrete modes and leapfrog half-step energy. Final scalar and half-step velocity are predicted, not a full learned trajectory. No actual acoustic apparatus/materials, transducer, detection, treatment, sonar, audio, blast or operational application; original legacy API unchanged. Actual dimensionless grid, no physical CAD.

### Civil full-car early-contact audit (preset #90)

The original `automotive_full_car_impact` remains an equivalent elastic full-length passenger-car early-contact pulse, not calibrated crashworthiness/occupant model. `full_car_refinement` independently audits the actual previously archived six native cases, full input/output hash identity, stored-field mass/energy/impulse and principal-stress invariant. Optional fixed-input axial mesh subdivision and time-step subdivisions preserve original mapped shape, regions, physical mass and contact law; they do not constitute transverse mesh convergence or new vehicle design. No performance optimization, full crush/rebound, injury, rating or material qualification. Case aliases remain unchanged.

### Ordinary terrestrial warm-water sensible storage cooldown

`--case civil_warm_water_storage` is independent ordinary stationary nonpressurized warm-water passive storage, radially lumped axial water bins coupled with annular r-z insulation FV and radial/end ambient losses. Actual meridian volume connectivity and CAD context, independent two-capacity matrix exponential and adiabatic controls, conservative component and per-step energy. Final/temperature-time integral outputs, no learned trajectory or resolved water circulation. No pressure, aerospace, propellant, cryogenic equipment, rating or optimization. Previously measured inert ground jacket unchanged, no alias.

### Civil full cargo hull axial refinement (preset #92)

`civil_full_ship_axial_refined` retains the original generic supported dry-cargo hull, physical region/face assignments and geometry as a conforming axial subdivision with original supports. Actual native CalculiX C3D8, pressure re-integrated on refined faces, independent Gauss constitutive strain energy/force/reaction and spectral invariant. Original `civil_full_ship` API/default unchanged. Full native geometry and fields archived; fixed stride-twelve surface and native-node query sample for practical CPU LPM, hence learned full-field work/equilibrium is explicitly not run. Sixfold axial subdivision chosen before new seed-9231 8×2 campaign, after representative 1/2/3/4/6 levels showed still significant 4→6 sensitivity; no mesh convergence claim. Native higher-precision NODE PRINT displacement checked against unchanged FRD before independent work/force replay, raw FRD residual retained. No floating equilibrium, detailed ship scantling/weld, fatigue or class qualification. Use `--case civil_full_ship_axial_refined`.

### Independent civilian static unthreaded drilling component

`--case civil_drill_joint_static` provides independent r-weighted axisymmetric Q4 on the same idealized piecewise-linear hollow upset profile with static axial force and base axial-only support/radial-free symmetry. Actual meridian and revolved CAD context, independent exact smooth pipe limit, force/energy/constitutive and mesh study; optional 3D CalculiX comparator with compatible tangential anchors, not equivalent to original radial anchor. Original drill_tool_joint and drill_pipe campaigns/inputs/results remain unchanged. No actual threads/contact, pressure, torsion, rotation, drilling dynamics, fracture, rating or optimization.

### Refined civil profiled elastoplastic coupon

`--case civil_profiled_plasticity` adds an opt-in native C3D8 profiled material specimen with nested axial/transverse geometry resolution and controlled load increments. Legacy `elastoplastic_profiled_coupon` and aliases retain their default deck and model contract. Full native integration-point stress tensors and PEEQ histories are archived, no clipping of nodal extrapolation or sample labels. The native admission checks force closure, free nodal residual, yield inequality under the tabulated isotropic hardening model, monotone nonnegative PEEQ, peak imposed displacement and actual final zero-force release. The external work quadrature is **not** a full energy/dissipation balance. The independent uniform-section small-strain bilinear J2 comparison is a limiting approximate control against NLGEOM, not exact for the profiled specimen. No material calibration, instability, fracture, industrial qualification or test-standard claim. Final cell means do not permit learned full-field equilibrium, stress history or work verification; those gates remain not run.

The refined case has one deterministic numerical increment retry at 0.0125 **only** when the initial native compression/free unload/plasticity screen fails at 0.025. Physical inputs, mesh and all admission criteria stay unchanged; the actual rejected native files are retained under the case folder's failed increment archive. Any subsequent failure still fails the design and complete campaign. This cannot establish unique stable equilibrium or general stability.

### Independent countercurrent water double-pipe axisymmetric thermal reference

`countercurrent_axisymmetric_cht` is complementary to `exchanger_double_pipe_refined`, `exchanger_cht` and `design_flow:double_pipe`; the original API and generator remain untouched. This is a real annular finite-volume conjugate thermal solve with 16/8/16 radial cells and 64 axial cells (2,560 cells), 160 backward-Euler steps over 40 s; geometric cell volumes/interfaces and actual radial and axial conductive fluxes and signed sensible advective fluxes are archived. Exact integrated fully developed laminar velocity profiles are prescribed rather than re-solving the 3D momentum/pressure system, so the original OpenFOAM problem is not validated by this complement. Tubular and annular inlets counterflow with Dirichlet temperature, outlets zero conductive normal flux, outer and wall ends insulated. Constant properties, no buoyancy, headers, fouling, phase change or certification. Final and immediately prior temperature rise snapshots support learned local/global/region balance gates, not full learned time history. Independent manufactured conduction and grid/time sensitivity are available through the case `run_convergence` function; no tuning on locked geometry groups.

Build 16 geometry-disjoint native cases and train 80 epochs:

```bash
python -m examples.industrial_lpm.run --case countercurrent_axisymmetric_cht --profile smoke --out runs/axisymmetric_cht --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 9231 --batch-designs 2
```

### Civil profiled multilayer refractory lining thermal reference

`--case civil_profiled_lining_thermal` adds an opt-in fixed actual 3D faceted profiled annular solid with material-aligned refractory/backing halves, nonuniform prescribed hot bulk history, cold film and insulated ends. Sparse Q1 trilinear conduction, row-summed sensible heat capacity and Robin trace, backward Euler. Native mesh, tags, full time history, material IDs and per-step energy inventory are saved. The final and discrete step-mean temperature rise enable an integrated learned global energy gate; the learned full history is not available. Independent straight-cylinder layered series-resistance steady control and separate planar slab limiting check. Original `furnace_lining` and distinct planar `furnace_wall` APIs unchanged; the planar helper is only a mathematical control in this campaign, not validation of that preset or a second trained campaign. No chemistry, radiative transport, fluid flow, recession, calibrated material or plant validation.

### Native rigid-carrier corner-point waterflood

`cornerpoint_waterflood_balance` is a separate native OPM Flow synthetic civil reservoir reference with five dipping/undulating strata, 24×16×5 fully active corner-point cells, four wells, explicit native controls, and 60-day waterflood. Unit water formation volume factor and strictly decreasing near-unity oil FVF (required by Flow PVDO parser), plus zero rock compressibility, permit independent pressure-dependent surface-volume oil/water carrier inventory using true native INIT pore volumes, binary restart saturation and native field/well cumulative summary totals. It does not change or validate the legacy compressible `oil_reservoir_corner_point` and distinct Cartesian `oil_reservoir` APIs. Independent geometric pore volume is also checked. Vertical stratigraphic count fixed; lateral mesh and adaptive report-cap sensitivity separate. No field/history/reserve qualification. Final learned fields check saturation, PVT pressure envelope and scheduled water-addition bound, not learned full mass balance (not run).

```bash
python -m examples.industrial_lpm.run --case cornerpoint_waterflood_balance --profile smoke --out runs/rigid_cornerpoint --geometries 16 --conditions 1 --epochs 80 --width 32 --code 16 --ensemble-heads 4 --seed 9231 --batch-designs 2
```
