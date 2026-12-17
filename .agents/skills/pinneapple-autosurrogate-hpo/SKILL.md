---
name: pinneapple-autosurrogate-hpo
description: Screen model candidates and run bounded hyperparameter search with AutoSurrogate.
license: Apache-2.0
---

# pinneapple-autosurrogate-hpo

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 15's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use auto_surrogate screen and search with explicit representation, train/validation data and Budget.
2. Record each rejection, parameter grid, seed and runtime; protect final test data.
3. Compare best observed configuration to simple baselines; never claim globally optimal or use unmeasured candidates.

## Deliver

Screening report, trial table, best observed model, validation score and untouched test plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/15-autosurrogate-and-hpo.md` — primary workflow and evidence.
- `src/pinneapple_neural/auto_surrogate.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
