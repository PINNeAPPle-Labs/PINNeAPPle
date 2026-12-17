---
name: pinneapple-uncertainty-gate
description: Translate measured uncertainty assessments into VeriPhysics evidence.
license: Apache-2.0
---

# pinneapple-uncertainty-gate

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect gate_from_assessment, checks_from_assessment and applicability_from_assessment.
2. Use actual held-out coverage, interval width and labeled OOD evidence when present.
3. Preserve input verdicts and do not claim this translator re-decides the case.

Inspect the actual source definitions for `checks_from_assessment`, `applicability_from_assessment`, `UncertaintyGate`, `gate_from_assessment` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Gate output and calibration gaps. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_veriphysics/uncertainty_gate.py` — primary implementation to inspect.
- `docs/guides/uncertainty_and_sensitivity.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
