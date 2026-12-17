---
name: pinneapple-data
description: Audit, ingest, pair and split simulation, CAE, CFD, sensor, mesh or field data for PINNeAPPle training. Use for CSV, NPZ, VTK, OpenFOAM, HDF5, dataset manifests, unit/mesh alignment, data readiness and leakage prevention.
license: Apache-2.0
---

# pinneapple-data

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Inventory real inputs without altering originals: producer and solver version, file format, case/geometry IDs, mesh and field arrays, units/frame, boundary conditions, time stamps, fidelity, license and provenance. Mark missing or unknown values explicitly; never invent units or sensor records.
2. Inspect a small sample for array shape, dtype, coordinates, node vs cell location, connectivity, field order, missing/nonfinite values, range, duplicate data and consistency across geometries. Use `pp.dataset.formats()` if available to distinguish reader availability from a nominal format list. Check the documentation and actual parser contract before ingesting.
3. Pair CAD/geometry and simulation by explicit IDs or manifest, never lexicographic file position. Verify one-to-one keys; refuse ambiguous or missing pairs. For heterogeneous CAE datasets use the `PhysicsDataBundle` schema and `run_gates` (available via `pp.dataset` in this checkout). Persist the manifest and array hashes; inspect gate results and license/units before training.
4. For a field-surrogate corpus with the factory, inspect its `dataset.json` format: named fields and units, design variables, paths, case/geometry IDs and splits. Run the documented `python -m pinneapple_arena.fieldbench validate <corpus>` only after confirming its availability and replacing the placeholder. For public/reference datasets inspect catalog, split and licensing first. `pp.datasets.audit` or `pinneapple_data.audit.audit_dataset` can audit suitable physics datasets: missing evidence is not a pass.
5. Split by independent simulation case/geometry; for transients or sensor streams use disjoint trajectories or chronological blocks as appropriate. Use `pinneapple_data.splits` and `pinneapple_data.leakage` where applicable. Reserve calibration data apart from training and final test. Fit normalization, feature transforms and sampling decisions on training only. Never randomly split points of the same geometry or overlapping time window into train and test for a generalization claim.
6. Record cases excluded, reasons and retained counts. If mesh remapping is needed, preserve entity identity and coverage and measure mapping error/conservation; do not silently mix node and cell data. Check reference solver convergence, conservation, physical bounds and applicable PDE/BC checks. Stop on critical failures; keep raw and cleaned data separate.

## Deliver

Data card with observed files, dimensions/units, field locations, case provenance, verified reader/API, split manifest, gate/audit findings, missing inputs and readiness verdict. Do not claim a dataset is physically correct from successful parsing alone. Hand an admissible dataset to the surrogate skill; if blocked, identify exactly what must be supplied or repaired.

## Repository references

- `src/pinneapple/dataset.py` — data facade and formats.
- `src/pinneapple/case_discovery.py` — explicit pairing.
- `src/pinneapple/case_manifest.py` — manifest contract.
- `src/pinneapple_data/splits.py` — group/time split API.
- `src/pinneapple_data/leakage.py` — leakage audits.
- `docs/dev/PHYSICS_AI_INTEROP.md` — schema, readers, adapters and gates.
- `docs/guides/dataset_audit.md` — dataset physics audit.
- `docs/guides/surrogate_factory.md` — factory data contract.
- `examples/physics_data_schema/01_pdebench_bundle.py` — offline synthetic schema example.
