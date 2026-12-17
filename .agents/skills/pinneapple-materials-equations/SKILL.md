---
name: pinneapple-materials-equations
description: Retrieve sourced material properties and compile dimensionally consistent equations for a study.
license: Apache-2.0
---

# pinneapple-materials-equations

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.materials.get and pp.equations only with declared temperature, pressure, dependence and validity ranges.
2. Read provenance and units for each property; catch UnsourcedProperty instead of guessing.
3. Check dimensionality and residual compiler support before building the model.

## Deliver

Material/property source table with validity and unit, equation specification and unresolved properties. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/34-engineering-knowledge-engine.md` — primary workflow and evidence.
- `src/pinneapple_data/materials.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
