---
name: pinneapple-component-library
description: Select engineering components and connect validated process elements with typed ports.
license: Apache-2.0
---

# pinneapple-component-library

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 42's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect pp.components catalog and component describe/evidence/port/run; verify geometry, parameter units, compatible solver and individual evidence.
2. Compose components only through matching physical quantities and directions; test conservation and coupled validation separately.
3. Do not infer plant-level accuracy from one component.

## Deliver

Component inventory and contracts, actual evidence, system integration checks and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/42-engineering-component-library.md` — primary workflow and evidence.
- `src/pinneapple_systems/process_components/catalog.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
