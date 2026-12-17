---
name: pinneapple-surrogate
description: Train, benchmark, export and query PINNeAPPle surrogate models for CFD, structural, thermal and other simulation data. Use for parametric regression, neural operators (FNO, DeepONet), mesh/point models (MeshGraphNet, Transolver), simulation-to-model pipelines, and verified predictions.
license: Apache-2.0
---

# pinneapple-surrogate

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Establish whether the target is scalar QoIs or fields, a fixed grid or changing geometry, static or transient, and the valid parameter/geometry envelope. Check for an appropriate zoo model before training. Confirm dataset readiness, independent splits, budget, hardware and accuracy/physics thresholds.
2. Select the existing high-level route:
   - Already-generated field corpus with a valid manifest: `pp.surrogates.SurrogateFactory(name).data(path).architectures(...).training(...).verification(...)`. Inspect the factory catalog and `plan()` before calling `run(out_dir=...)`. Inspect `result.verdict`, `result.dataframe()`, `result.report()` and the saved prediction. The factory's `.simulate(...)` records a stage but is not implemented on this route; do not pretend it generated training data. Its `.physics(...)` records checks, not a physics loss.
   - Configured problem/campaign or physics-only training: `pp.SurrogatePipeline.from_preset(name)` or construct it from the documented config. Inspect `describe()` and stage prerequisites before `run()`; retain `result.to_markdown()`, metrics, gates and artifact paths. Use `pipeline.predict_verified(...)` for the actual query and inspect the decision.
   - Direct model construction: inspect `pp.surrogate.representation` and `pp.surrogate.build` and the supported model/representation table. Follow the walkthrough for train, predict, evaluate, save/load and export; a toy batch is a smoke demonstration, not training evidence. Prefer built-in trainers/adapters rather than hand-written loops.
3. Choose candidates according to representation: GP/MLP for small parametric QoIs, FNO for fixed regular grids, DeepONet for branch/trunk inputs, POD/regression for compact parameterized fields, mesh GNN or point/geometry-aware operator for unstructured fields. Confirm actual registered names and installed backends. For changing meshes, retain geometry identity and connectivity; a reshape is not a valid mesh transfer.
4. Compare methods with identical independent splits, preprocessing, seeds, training/selection budget and scoring support. Select on validation, not final test; report held-out per-case and per-quantity errors in physical units, reference provenance and failure modes. For a speedup claim, record hardware, batch, warmup, solver fidelity, training/data cost and inference-vs-reference time; do not repeat benchmark numbers as today's measured outcomes.
5. Apply physical and data gates, calibration on independent cases, OOD checks and export/reload parity. Inspect each required gate even when the run completed. Reject or review queries beyond the validated range; never use an unverified prediction for optimization or deployment. If gates fail, preserve the result and propose new data or corrections before retrying.

## Deliver

Reproducible config or minimal verified program, artifact locations actually created, split and representation contract, comparison and trust decision, applicability bounds, uncertainties, limitations and exact run/test status. A plan is not a trained model; no performance or validation claim without measured evidence.

## Repository references

- `docs/guides/surrogate_factory.md` — factory contract, plan and verdict.
- `docs/guides/surrogate_pipeline.md` — pipeline, stages and gates.
- `docs/guides/neural_operators.md` — architecture input contracts.
- `src/pinneapple/surrogate.py` — public surrogate facade.
- `src/pinneapple_pipeline/pipeline.py` — pipeline implementation.
- `examples/surrogate_pipeline/01_parametric_surrogate.py` — supervised parametric example.
- `examples/surrogate_pipeline/02_physics_only_pinn.py` — physics-only example.
- `docs/program/walkthrough/code/05_surrogate.py` — small direct-model smoke example.
- `examples/validation/02_fno_darcy_onnx.py` — export and validation/OOD example.
