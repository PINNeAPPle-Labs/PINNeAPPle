---
name: pinneapple-interval-calibration
description: Calibrate and compare prediction intervals, propagate an uncertainty budget and assess coverage.
license: Apache-2.0
---

# pinneapple-interval-calibration

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 21's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect calibration_report and GUM Contribution/budget.
2. Record sources, sensitivities, degrees of freedom and correlations as appropriate; compare nominal vs empirical coverage with exact binomial interval and interval width on independent data.
3. Do not widen intervals after seeing test outcomes or equate one sigma with calibrated coverage.

## Deliver

Coverage/width table, sample counts, uncertainty budget with units and admission decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/21-uncertainty-calibration-and-propagation.md` — primary workflow and evidence.
- `src/pinneapple_analysis/uncertainty/gum.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
