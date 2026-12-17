---
name: pinneapple-uncertainty-lab
description: Calibrate prediction intervals and route uncertain cases to reference solvers.
license: Apache-2.0
---

# pinneapple-uncertainty-lab

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect documented model or ONNX entry, reference data and limits.
2. Calibrate on disjoint cases and compare held-out coverage, width and region gates.
3. Check surrogate-versus-solver routing and propagated uncertainty.

## Deliver

Calibration report and method limitations. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/uncertainty_lab.md` — primary workflow and evidence.
- `docs/guides/uncertainty_and_sensitivity.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
