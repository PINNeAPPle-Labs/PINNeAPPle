---
name: pinneapple-physicsnemo-verification
description: Validate PhysicsNeMo or other external operator-model predictions using PINNeAPPle without retraining the external model.
license: Apache-2.0
---

# pinneapple-physicsnemo-verification

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the repository's external-framework trust guide and actual exported data/model version; verify grid and mesh support, field units and training envelope.
2. Compute appropriate reference-independent residual, flux, BC and OOD checks, compare held-out reference when available.
3. Report external model and VeriPhysics scope independently.

## Deliver

Framework/model provenance, checks and verdict by regime, absent reference and scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/physicsnemo_trust.md` — primary workflow and evidence.
- `examples/validation/02_fno_darcy_onnx.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
