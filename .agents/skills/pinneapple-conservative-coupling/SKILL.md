---
name: pinneapple-conservative-coupling
description: Transfer fields between nonmatching discretizations and test coupled multiphysics convergence.
license: Apache-2.0
---

# pinneapple-conservative-coupling

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 33's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect transfer_1d/transfer_2d and convergence for one-way, Gauss-Seidel or monolithic coupling.
2. Specify interface measure, units and orientation, measure coverage and integral conservation; report uncovered regions.
3. Track interface residual/contraction rate and reject nonconverged coupled loops.

## Deliver

Coupling strategy, transfer coverage and conservation error, residual history and convergence decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/33-multiphysics-coupling-engine.md` — primary workflow and evidence.
- `src/pinneapple_simulation/multiphysics/transfer.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
