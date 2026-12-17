---
name: pinneapple-uncertainty-method-selection
description: Select UQ estimators for epistemic, aleatoric, propagation or external-model uncertainty.
license: Apache-2.0
---

# pinneapple-uncertainty-method-selection

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect uncertainty.inventory available/by_kind and external_uq requirements.
2. Match estimator to model/data access; declare type, units, confidence level and assumptions.
3. Use separate calibration data and assess coverage/width; combine uncertainties only with justified dependence assumptions.

## Deliver

UQ method and reason, prerequisites, uncertainty decomposition, calibration result and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/20-uncertainty-quantification-engine.md` — primary workflow and evidence.
- `src/pinneapple_analysis/uncertainty/inventory.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
