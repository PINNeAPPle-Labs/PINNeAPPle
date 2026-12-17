---
name: pinneapple-experimental-metrology
description: Compare real measurements and model results with instrument calibration and uncertainty budgets.
license: Apache-2.0
---

# pinneapple-experimental-metrology

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect VeriPhysics metrology Calibration/Instrument/Measurement/Repeatability and records.
2. Verify calibration source/range, resolution, repeatability, timestamp and measurement origin; propagate uncertainty and compare against declared reference tolerance.
3. Label experimental, numerical and analytical evidence correctly; reject synthetic records as experiments.

## Deliver

Instrument evidence, corrected measurement and uncertainty, reference comparison and claim scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/43-experimental-validation-and-metrology.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/metrology.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
