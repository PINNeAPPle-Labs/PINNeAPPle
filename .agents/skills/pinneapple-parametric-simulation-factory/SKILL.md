---
name: pinneapple-parametric-simulation-factory
description: Build a reproducible reference simulation campaign with design of experiments, geometry, solver, dataset and QC.
license: Apache-2.0
---

# pinneapple-parametric-simulation-factory

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Construct a DesignStudy, simulator, geometry/DOE and budget for run_factory.
2. Validate the baseline first; plan designs with physical constraints and stable case IDs, retain each simulator's inputs, logs and units.
3. Inspect kept/rejected row decisions; never replace failed simulations with fabricated numerical labels.

## Deliver

Campaign design, resource budget, baseline and row-level QC, retained dataset and rejected reasons. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/11-parametric-simulation-factory.md` — primary workflow and evidence.
- `src/pinneapple_autolab/factory/factory.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
