---
name: pinneapple-physicsnemo-verification
description: Validate PhysicsNeMo or other external operator-model predictions using PINNeAPPle without retraining the external model.
license: Apache-2.0
---

# pinneapple-physicsnemo-verification

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the repository's external-framework trust guide and actual exported data/model version; verify grid and mesh support, field units and training envelope.
2. Compute appropriate reference-independent residual, flux, BC and OOD checks, compare held-out reference when available.
3. Report external model and VeriPhysics scope independently.

## Deliver

Framework/model provenance, checks and verdict by regime, absent reference and scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/physicsnemo_trust.md` — primary workflow and evidence.
- `examples/validation/02_fno_darcy_onnx.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
