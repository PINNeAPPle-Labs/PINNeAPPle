---
name: pinneapple-lpm-stage-gates
description: Evaluate fail-closed LPM campaign data, holdout and publication gates.
license: Apache-2.0
---

# pinneapple-lpm-stage-gates

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect data_audit, model_audit and veriphysics_audit.
2. Check solver status, consistent finite arrays and measured holdout criteria.
3. Preserve blocked or rejected states and never equate a generated report with approval.

Inspect the actual source definitions for `data_audit`, `model_audit`, `veriphysics_audit`, `report` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Gate decisions and corrective evidence needs. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/gates.py` — primary implementation to inspect.
- `src/pinneapple/lpm/native_validation.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
