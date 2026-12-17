---
name: pinneapple-fno-grid-fields
description: Train and verify Fourier neural operators on regular-grid PDE field mappings, including Burgers and Darcy data.
license: Apache-2.0
---

# pinneapple-fno-grid-fields

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect FNO dimensionality, channel/grid conventions, modes and fixed spatial coordinates.
2. Verify solver labels and independent initial-condition/case split; compare field-relative L2 and spectrum on unseen fields, check boundary and PDE/flux where appropriate, confirm exported ONNX parity and reject unsupported grids.

## Deliver

Grid/channel contract, training and test error, spectral/physical gate and export evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/19_fno_neural_operator.py` — primary workflow and evidence.
- `examples/validation/02_fno_darcy_onnx.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
