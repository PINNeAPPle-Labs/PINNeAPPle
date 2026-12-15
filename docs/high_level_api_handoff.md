# Unified High-Level Physics AI API — completion handoff

Continue existing draft PR #3280 on branch `feat/unified-high-level-api`, not a new implementation. Existing backlog: #3250–#3267 and #3270–#3279 (28 issues). Last implementation checkpoint: 3e21ce630acf1f16e864282a61cbfe2ae6780feb. All code is already committed; tests have been authored but not run in this development sequence. No merge or release yet.

## Execution order and acceptance checklist
- [ ] P0: sync branch with main, resolve conflicts, inventory public APIs and existing native modules; run baseline and new tests; fix imports, optional dependencies, compatibility and packaging.
- [ ] P0 Data ingestion (#3252): finish JSON, CGNS, XDMF, Zarr, Exodus, point/cell fields, schema discovery, multiple simulations per geometry, time series, units, BC/IC/material/operating metadata, solver adapters (OpenFOAM, SU2, CalculiX, FEniCS, OPM Flow; a commercial multiphysics platform/a commercial CAE platform exported formats), duplicate content detection, provenance, partial reads, cache, parallel ingestion, S3 and out-of-core tests. Reuse native dataset contracts. Existing files: case_manifest.py, case_discovery.py, simulation_fields.py, case_dataset.py, ingestion_audit.py under pinneapple/.
- [ ] P0 Geometry/preprocessing (#3253–#3254): CAD/mesh validation, DXF/STEP, fluid domain and boundary tagging, SDF, architecture-specific input and output transforms, shared physical evaluation mesh, train-only normalization, leakage checks including duplicate geometry hashes.
- [ ] P0 Surrogate factory/benchmark (#3255–#3256): complete GNN/U-Net/FNO/DeepONet/hybrid/PINN/MLP adapters, multichannel outputs, automatic representation selection, independent inference, safe persistence for every supported architecture, retain winning weights, equal-budget repeated trials, accuracy/latency/memory/speedup and physical metrics. No test-set selection. Existing case_workflow, native_training_adapter, spatial_training_adapter, case_benchmark, surrogate_model, surrogate_artifacts.
- [ ] P0 Trust (#3257–#3259): native VeriPhysics gates, Evidence Ledger, physical checks on new predictions, uncertainty and applicability integration, calibration identity including preprocessing and data provenance, independent calibration/test groups, calibrated coverage evaluation; no implicit approval. Existing case_verification, prediction_bundles, prediction_checks, geometry_applicability, surrogate_uncertainty, case_conformal, calibration_artifact.
- [ ] P1 remaining verticals (#3260–#3267, #3270–#3272): simulation, inverse, optimization, uncertainty/sensitivity, digital twins, forecasting, physics discovery, active learning, transfer/meta learning, foundation models and model/dataset hub. Wrap existing native engines; avoid duplicate implementations.
- [ ] P1 delivery (#3273–#3275): industrial visualization, VTK/VTU/ONNX export where supported, deployment, common Python/YAML/CLI/MCP contracts.
- [ ] P1 Studio (#3276): connect project/dataset/model registry, workflows, inference, verification, evidence and visualizations.
- [ ] Release gates (#3277–#3279): full regression suite, installed wheel smoke tests, docs/migration, reproducible industrial E2E CFD/thermal/structural cases with independent references and saved artifacts; review and merge only after gates pass, publish versioned release.

## Target UX (aspirational, not currently executable end to end)
pp.data.load(geometry="cad/*.step", simulations="sim/*.h5", fields=...)
data.audit(hashes=True)
pp.surrogate.benchmark(data, architectures=["gnn","fno","unet","pinn"], ...)
results.best(verified_only=True) -> usable trained model
model.predict(...), model.verify_prediction(...), model.trust_report(...), model.save(...), model.deploy(...)

## Resume commands
```bash
git fetch origin
git switch feat/unified-high-level-api
git pull --ff-only origin feat/unified-high-level-api
python -m pip install -e .
python -m pytest --collect-only -q
python -m pytest -q
```
Install documented optional extras and solver dependencies as required; record missing dependencies rather than treating skipped tests as passes. Run focused tests first if full suite is expensive. Do not assume GitHub Actions quota is available; run locally and attach logs. Define 100% as completion of agreed checklist and verified acceptance criteria, not support for every conceivable solver/format. Record unsupported cases explicitly.

Master tracking issue: #undefined
