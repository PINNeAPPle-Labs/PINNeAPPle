---
name: pinneapple-automatic-solver-selection
description: Use the PINNeAPPle solver selector to produce a reasoned solver choice or refuse an unsupported case.
license: Apache-2.0
---

# pinneapple-automatic-solver-selection

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Run spec consistency checks, inspect available() and select(spec) in solver_selection, and retain evidence/rationale and rejected alternatives.
2. Check that the installed solver, domain, mesh and closure match the case; if no candidate can solve it report refusal, do not force a method from a similar problem.

## Deliver

Selection status, candidate exclusions, evidence, prerequisite and recommended reference. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/09-automatic-solver-selection.md` — primary workflow and evidence.
- `src/pinneapple_physics/solver_selection.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
