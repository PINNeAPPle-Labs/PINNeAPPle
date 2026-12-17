---
name: pinneapple-external-model-adapter
description: Adapt external callable, Torch, scikit-learn, XGBoost, Keras, JAX or ONNX models for VeriPhysics checks.
license: Apache-2.0
---

# pinneapple-external-model-adapter

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
