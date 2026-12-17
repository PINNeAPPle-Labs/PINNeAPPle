---
name: pinneapple-residual-error-bounds
description: Estimate error from a physics residual using supported guaranteed elliptic bounds or calibrated empirical bounds.
license: Apache-2.0
---

# pinneapple-residual-error-bounds

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect ResidualErrorCalibrator/darcy_problem/energy_error_bound and assumptions of discretized linear elliptic theory and coefficient positivity.
2. Compare theoretical vs empirical bound using independent calibration and stress tests; record applicability and coverage, never advertise bound outside assumptions.

## Deliver

Residual, physical error/bound with units, coverage and theory applicability decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/residual_error_bound.md` — primary workflow and evidence.
- `src/pinneapple_analysis/uncertainty/residual_bound.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
