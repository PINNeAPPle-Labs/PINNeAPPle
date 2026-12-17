---
name: pinneapple-parametric-simulation-factory
description: Build a reproducible reference simulation campaign with design of experiments, geometry, solver, dataset and QC.
license: Apache-2.0
---

# pinneapple-parametric-simulation-factory

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 11's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Construct a DesignStudy, simulator, geometry/DOE and budget for run_factory.
2. Validate the baseline first; plan designs with physical constraints and stable case IDs, retain each simulator's inputs, logs and units.
3. Inspect kept/rejected row decisions; never replace failed simulations with fabricated numerical labels.

## Deliver

Campaign design, resource budget, baseline and row-level QC, retained dataset and rejected reasons. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/11-parametric-simulation-factory.md` — primary workflow and evidence.
- `src/pinneapple_autolab/factory/factory.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
