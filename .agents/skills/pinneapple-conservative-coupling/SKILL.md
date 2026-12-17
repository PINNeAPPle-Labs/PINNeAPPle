---
name: pinneapple-conservative-coupling
description: Transfer fields between nonmatching discretizations and test coupled multiphysics convergence.
license: Apache-2.0
---

# pinneapple-conservative-coupling

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect transfer_1d/transfer_2d and convergence for one-way, Gauss-Seidel or monolithic coupling.
2. Specify interface measure, units and orientation, measure coverage and integral conservation; report uncovered regions.
3. Track interface residual/contraction rate and reject nonconverged coupled loops.

## Deliver

Coupling strategy, transfer coverage and conservation error, residual history and convergence decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/33-multiphysics-coupling-engine.md` — primary workflow and evidence.
- `src/pinneapple_simulation/multiphysics/transfer.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
