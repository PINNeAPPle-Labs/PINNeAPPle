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
