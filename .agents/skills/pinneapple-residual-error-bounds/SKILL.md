---
name: pinneapple-residual-error-bounds
description: Estimate error from a physics residual using supported guaranteed elliptic bounds or calibrated empirical bounds.
license: Apache-2.0
---

# pinneapple-residual-error-bounds

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect ResidualErrorCalibrator/darcy_problem/energy_error_bound and assumptions of discretized linear elliptic theory and coefficient positivity.
2. Compare theoretical vs empirical bound using independent calibration and stress tests; record applicability and coverage, never advertise bound outside assumptions.

## Deliver

Residual, physical error/bound with units, coverage and theory applicability decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/residual_error_bound.md` — primary workflow and evidence.
- `src/pinneapple_analysis/uncertainty/residual_bound.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
