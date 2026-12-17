---
name: pinneapple-fno-grid-fields
description: Train and verify Fourier neural operators on regular-grid PDE field mappings, including Burgers and Darcy data.
license: Apache-2.0
---

# pinneapple-fno-grid-fields

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect FNO dimensionality, channel/grid conventions, modes and fixed spatial coordinates.
2. Verify solver labels and independent initial-condition/case split; compare field-relative L2 and spectrum on unseen fields, check boundary and PDE/flux where appropriate, confirm exported ONNX parity and reject unsupported grids.

## Deliver

Grid/channel contract, training and test error, spectral/physical gate and export evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/19_fno_neural_operator.py` — primary workflow and evidence.
- `examples/validation/02_fno_darcy_onnx.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
