---
name: pinneapple-dimensional-consistency
description: Check equation terms, declared dimensions and units before physical model training or inference.
license: Apache-2.0
---

# pinneapple-dimensional-consistency

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use pp.check_dimensions and declared coordinate/field/parameter units.
2. Reconcile derived units term by term including derivatives and coefficients; distinguish nondimensional symbols and scaling from physical-unit inputs.
3. Refuse ambiguous or incompatible terms and fix the specification, not the tolerance.

## Deliver

Dimensional audit with expression terms, expected and actual units, assumptions and correction plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/dimensional_check.md` — primary workflow and evidence.
- `src/pinneapple/equations.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
