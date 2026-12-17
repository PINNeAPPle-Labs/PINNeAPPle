---
name: pinneapple-interval-calibration
description: Calibrate and compare prediction intervals, propagate an uncertainty budget and assess coverage.
license: Apache-2.0
---

# pinneapple-interval-calibration

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect calibration_report and GUM Contribution/budget.
2. Record sources, sensitivities, degrees of freedom and correlations as appropriate; compare nominal vs empirical coverage with exact binomial interval and interval width on independent data.
3. Do not widen intervals after seeing test outcomes or equate one sigma with calibrated coverage.

## Deliver

Coverage/width table, sample counts, uncertainty budget with units and admission decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/21-uncertainty-calibration-and-propagation.md` — primary workflow and evidence.
- `src/pinneapple_analysis/uncertainty/gum.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
