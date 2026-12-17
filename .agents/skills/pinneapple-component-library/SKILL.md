---
name: pinneapple-component-library
description: Select engineering components and connect validated process elements with typed ports.
license: Apache-2.0
---

# pinneapple-component-library

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.components catalog and component describe/evidence/port/run; verify geometry, parameter units, compatible solver and individual evidence.
2. Compose components only through matching physical quantities and directions; test conservation and coupled validation separately.
3. Do not infer plant-level accuracy from one component.

## Deliver

Component inventory and contracts, actual evidence, system integration checks and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/42-engineering-component-library.md` — primary workflow and evidence.
- `src/pinneapple_systems/process_components/catalog.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
