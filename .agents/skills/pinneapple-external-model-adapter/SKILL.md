---
name: pinneapple-external-model-adapter
description: Adapt external callable, Torch, scikit-learn, XGBoost, Keras, JAX or ONNX models for VeriPhysics checks.
license: Apache-2.0
---

# pinneapple-external-model-adapter

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 19's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect model_adapter from_* constructors and ModelContract, define input/output order and units, Jacobian/step only when actually supported.
2. Require safe artifacts; do not deserialize untrusted pickle/code.
3. Probe finite predictions and gradient provenance, run check_model and retain NOT RUN checks.
4. Missing access is not evidence of physics compliance.

## Deliver

Adapter capability contract, safe artifact assessment, measured checks, unknowns and verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/19-universal-external-model-adapter.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/model_adapter.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
