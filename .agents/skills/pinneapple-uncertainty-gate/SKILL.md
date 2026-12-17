---
name: pinneapple-uncertainty-gate
description: Translate measured uncertainty assessments into VeriPhysics evidence.
license: Apache-2.0
---

# pinneapple-uncertainty-gate

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect gate_from_assessment, checks_from_assessment and applicability_from_assessment.
2. Use actual held-out coverage, interval width and labeled OOD evidence when present.
3. Preserve input verdicts and do not claim this translator re-decides the case.

Inspect the actual source definitions for `checks_from_assessment`, `applicability_from_assessment`, `UncertaintyGate`, `gate_from_assessment` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Gate output and calibration gaps. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_veriphysics/uncertainty_gate.py` — primary implementation to inspect.
- `docs/guides/uncertainty_and_sensitivity.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
