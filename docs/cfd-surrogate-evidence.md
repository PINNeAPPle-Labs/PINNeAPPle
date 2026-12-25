# Civil internal-flow CFD surrogate evidence contract

This change hardens the existing FreeCAD/OpenFOAM parameter-sweep route, not
every CFD solver or every geometry-learning framework. Numerical agreement is
not experimental validation; all resulting surrogates remain research-only.

## Findings and corrections
- Sequential sweep IDs previously allowed a different design or specification
  to overwrite the design file before terminal results were skipped. The sweeps
  and direct run now bind complete resolved inputs, specification, external
  document bytes (if used), and pipeline implementation file hashes to a
  dedicated run folder. A changed or unidentified prior run requires a new
  folder; existing files are never silently reinterpreted. These are content
  identities, not a signature or a full transitive software supply-chain hash.
- The default fitting route previously included rejected runs. It now only
  admits solver-passed labels with matching case/evidence metadata; rejects
  ambiguous duplicate input vectors, missing or nonfinite fields, repeated
  case identities and absent groups. Numerical source evidence is recorded
  from the solver's run record and measured artefact hash; external CSV claims
  are not independently authenticated.
- The former study used random row splits. Existing grouped split tooling now
  makes all train/development/test/unseen-geometry partitions disjoint.
  Use at least eight genuinely distinct geometry groups (mesh refinements and
  operating repeats of one geometry are not new geometries). A custom group may
  merge, but not fragment, the original groups. Insufficient independent data
  fails closed. A held-out geometry is not necessarily an extrapolative input.
- The workflow node displays the validation ranking, selected model's held-out
  numerical metrics, train-only mean baseline and split group counts. It never
  marks a result as authorized for deployment. The selected generic surrogate
  is retained for compatibility; use `predict_screened(study, inputs)` to refuse
  inputs outside the training envelope rather than extrapolate silently.
- Internal-flow postprocessing now requires native solved U, kinematic p and
  volumetric phi fields and their dimensional headers, positive finite mesh
  volumes, correctly aligned finite arrays and exact populated patch mapping.
  It rejects a missing phi rather than using a reconstructed flux for evidence.
  Both global boundary and cell-wise L1 continuity are evaluated from native
  phi using the declared mass tolerance. Scalar fields must exist and match
  the dimensionless passive-scalar convention of this pipeline.
- The numerical source check does not replace spatial, temporal and physical
  model verification. Existing numerical mesh checks, solver residual/log
  interpretation, reference checks and conservation are distinct from model
  prediction accuracy. No speedup from incomparable wall-clock runs is claimed.

## Reproduce

```python
from pinneapple_simulation.pipelines.freecad_openfoam import Sweep, fit_surrogate
from pinneapple_simulation.pipelines.freecad_openfoam.studies import heated_pipe
from pinneapple_simulation.pipelines.freecad_openfoam.sweep import predict_screened

# Example only: actual native runtime and a valid CAD backend are required.
spec = heated_pipe(12, backend="freecad", procs=1)
design = [{"D": d, "Re": re} for d in range(8, 20) for re in (80, 100)]
sweep = Sweep(spec, design, "civil-water-study")
rows = sweep.run()
# Only the accepted and integrity-checked rows enter fitting.
study = fit_surrogate(rows, ["D", "Re"], ["Nu_m"], methods=["ridge"])
prediction = predict_screened(study, {"D": 10, "Re": 80})
```

Check the actual CAD parameter bounds before running. A NumPy fake CAD backend
is a procedural geometry stand-in, not FreeCAD nor a production CAD validation.
A single geometry with varying operating parameters cannot meet the geometry
holdout contract. Failed cases remain in the sweep for audit.

Further work: exact source identity across transitively imported modules and
external solver versions; complete native field archives and timestamped
per-case mesh/time convergence; independently validated thermal/flow quantities
and bias against experiments; robust BC/material schemas and units; mesh-based
surrogate representation with permutation and discretization invariance;
validation-only conformal/empirical uncertainty (geometry-cluster calibration);
nonlinear field conservation and independent CFD comparisons. The separate
`case_surrogate` point-cloud workflow lacks strict boundary-condition identity,
full geometry-group splits, field-volume and wall-flux conservation, and a
serving qualification policy; this PR deliberately does not rebrand that
workflow as industrially validated. The existing exchanger F3 verifier already
marks external evidence unauthenticated and returns no deployment authorization,
but is not yet integrated as a mandatory case-specific training gate here.

## Professional workflow: simulation qualification before surrogate training

| Stage | Required evidence before numerical labels are admitted | Optional or additional evidence |
|---|---|---|
| Define the question | Civil application, intended outputs and units, regime/model assumptions, domain and relevant length/time scales; declared operating and geometric envelope | Calibration and experimentally justified uncertainty, signed engineering plan |
| Construct the physical case | Geometry source/version, actual dimensions and units, named nonoverlapping boundary patches, fluid/material properties, equation/closure/solver selection, initial and boundary conditions, solver/time and convergence criteria | Licensed production CAD, measured material properties and inlet profiles |
| Mesh | Saved real connectivity/geometry, quality and positive volumes, patch mapping, dimensions in metres, representative mesh convergence | Formal grid convergence index/uncertainty, near-wall resolution checks appropriate to turbulence regime |
| Native solve | Actual executable/version and logs, no fallback analytical labels, successful completion and finite appropriate residual histories, exact final field time, native U/p/phi dimensions and aligned finite fields; separate scalar stage log, exact final T and frozen flow | Additional nonlinear convergence, wall-y+ regime, transient timestep study and stationarity checks appropriate to the modeled physics |
| Verify numerical case | Discrete cell and boundary mass balance, relevant thermal/force/flux checks, independent analytical/manufactured or published reference at matched conditions; quarantine rejected, missing or stale outputs | A validated high-fidelity reference and quantified modeling/discretization errors on each representative design region; thermal energy closure for coupled heat-transfer cases |
| Generate campaign | Predeclared bounds, physical parameter groups, solver settings, deterministic identity for every case, attached provenance receipts and hashes, report all failures | Adaptive sampling only with a separately frozen evaluation split, per-design mesh convergence, real experimental labels |
| Model and evaluate | Only admitted finite labels, physical groups disjoint across train/development/test/unseen geometry, train-only preprocessing/baseline, validation-only candidate selection, independent heldout metrics and limitations, refuse out-of-envelope inference | Independent external test, validation-only calibrated grouped uncertainty, field/BC/conservation checks on predictions, operational robustness and engineering review |

A verified numerical record is a necessary condition, never a sufficient one,
for industrial deployment. A low residual is not a proof of correct physics;
an unvalidated mesh, wrong BC or intermediate field can be numerically smooth
and still yield a wrong training target. Record the final output files as well
as log histories. For the passive scalar sequence, the old script's 20-step
write interval could save iteration 120 when the scalar solver actually ended at
134; such snapshots are quarantined. The corrected script writes each scalar
iteration (retaining two), requires the exact final temperature and frozen
native flow fields, and independently checks final-iteration residuals including
the logged scalar linear tolerance. This is a dimensionless passive-scalar
reference, **not** a conjugate heat-transfer qualification. Scalar field names
other than native `T` are rejected rather than silently mapped.

The sweep's terminal evidence record rechecks the original Runner's immutable
CAD, mesh, final field, log and postprocess receipts; the intentionally mutable
initial case directory is not treated as a final-state checksum. Save raw case
inputs, logs, native mesh/fields, result and manifest as a separate archive.
Hashes detect discrepancies, not maliciously rewritten evidence. Actual vendor
code, system libraries and environment must be pinned externally for long-term
reproducibility. Qualification and deployment authorization remain explicitly
false; a qualified CFD engineer must review modeling choices and applicability.

Run the small, separately labeled native benchmarks:
```bash
python examples/cfd_civil_evidence/run.py --folder civil-refinement
python examples/cfd_civil_evidence/campaign.py --folder civil-campaign --parallel 2
```
The first uses three spatial resolutions of **one** geometry: it is not a
training dataset. The second freezes 12 independent geometry designs and
runs the medium resolution; per-design convergence is not claimed. It trains
only if at least eight independent accepted groups are available. It uses an
80-optimizer-step MLP and a polynomial ridge candidate, with validation-only
selection, shared split and train-only mean baseline. It evaluates numerical
scalar indicators only; it does not train field LPMs or qualify a physical
heat-exchanger model. The `--fit-existing` option rechecks native labels and
identity before fitting; it does not run the solver again.

### Executed research check (OpenFOAM v1912, CPU, procedural CAD)

After correcting the stale scalar snapshot, the same three meshes were rerun.
The native scalar solve now writes exactly its last iteration (165, 157, 134;
frozen flow iterations 145, 137, 114). The final scalar initial residuals were
1.26e-8, 4.39e-10 and 1.58e-11, and final linear residuals below 1e-12.
All declared numerical criteria passed.

| Requested cells across diameter | Actual cells | Nu | Error vs Hausen 4.691881 | Total dp [Pa] | Developed velocity relative L2 |
|---|---:|---:|---:|---:|---:|
| 8 | 6,656 | 4.908399 | 4.615% | 0.573088 | 4.128% |
| 12 | 21,504 | 4.799179 | 2.287% | 0.581805 | 2.295% |
| 16 | 53,248 | 4.749109 | 1.220% | 0.586813 | 1.691% |

Independent Poiseuille pressure-gradient reference: 3.2 Pa/m; numerical
gradients 3.191574, 3.209423 and 3.216095 Pa/m. Gradient error is small but
not monotonic. Medium-to-fine changes: Nu 1.054%, total dp 0.853%, gradient
0.207%. This does not establish general mesh convergence or field validity.
The earlier intermediate snapshots and first missing-runtime dependency attempt
are retained separately and not accepted for model training.

In the predeclared twelve-design research campaign, all 12 distinct geometry
groups executed and passed the corrected native admission. Meshes contained
19,488–24,192 cells. Maximum global flux error 1.013e-8 and cell-wise L1 flux
error 3.789e-7; Hausen relative error 1.783–2.543%.
Group split: 5 train, 2 development, 3 held-out test, 2 unseen-geometry shift.
A genuine 8,834-parameter MLP ran 80 optimizer steps (best validation step 48)
and was chosen on validation (nRMSE 0.4280 vs polynomial ridge 1.4818).
Locked test nRMSE 2.0046 versus train-only mean baseline 1.8647; unseen
geometry shift nRMSE 0.4849 versus 2.1736. Generic study trust: **REJECT**.
The out-of-envelope probe returned null, not extrapolated predictions.

Run the separate existing-model VeriPhysics check (no refit):
```bash
python examples/cfd_civil_evidence/verify_surrogate.py --folder civil-campaign
```
The predeclared 5% relative L2 accuracy gate fails pressure drop (16.312%
test, 9.804% shift), passes Nusselt (4.187%, 0.336%) and both partitions'
finite positive QoIs. **REJECT: 4 passed, 2 failed, 5 not run** (field
conservation, boundary/PDE residual, experimental validation and calibrated
grouped UQ cannot be claimed for this scalar study). Do not deploy or select
a new model on these locked results. Numerical-data admission is separate
from the surrogate's trust decision. Multiple new geometry groups and
representative per-design grid/physical verification, independent external
tests, uncertainty calibration, and field-level modeling are still required.

For weights-only catalog storage, export the self-produced, trusted campaign
checkpoint into numeric NPZ + JSON:

    python examples/cfd_civil_evidence/export_safe_model.py --folder civil-campaign

The exporter checks the original archive hash and architecture before loading,
then verifies bitwise-identical predictions on all 12 native design rows and
exact OOD flags including an outside query. The exported 5→64→64→64→2 MLP
weights, normalization and OOD metadata load with NumPy allow_pickle=False;
use the export module's predict_screened for guarded research inference.
Original pickle remains private and must not be distributed as a public model.
The safe export does not change the REJECT status.
