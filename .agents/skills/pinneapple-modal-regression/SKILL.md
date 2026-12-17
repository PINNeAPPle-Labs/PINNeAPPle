---
name: pinneapple-modal-regression
description: Train tabular structural natural-frequency models with dimensional and metamorphic physics checks.
license: Apache-2.0
---

# pinneapple-modal-regression

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the cantilever-frequency example, material/geometry bounds and Euler-Bernoulli reference assumptions.
2. Compare log-law regression and MLP under same inputs and split, test stiffness/density scaling and independent frequency errors; guard regime/geometry range.

## Deliver

Frequency model/units, reference and metamorphic relations, held-out errors and range. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/12_regression_cantilever_modal.py` — primary workflow and evidence.
- `docs/guides/dimensional_check.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
