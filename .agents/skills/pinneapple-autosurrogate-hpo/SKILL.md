---
name: pinneapple-autosurrogate-hpo
description: Screen model candidates and run bounded hyperparameter search with AutoSurrogate.
license: Apache-2.0
---

# pinneapple-autosurrogate-hpo

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use auto_surrogate screen and search with explicit representation, train/validation data and Budget.
2. Record each rejection, parameter grid, seed and runtime; protect final test data.
3. Compare best observed configuration to simple baselines; never claim globally optimal or use unmeasured candidates.

## Deliver

Screening report, trial table, best observed model, validation score and untouched test plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/15-autosurrogate-and-hpo.md` — primary workflow and evidence.
- `src/pinneapple_neural/auto_surrogate.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
