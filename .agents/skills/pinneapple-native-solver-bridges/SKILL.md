---
name: pinneapple-native-solver-bridges
description: Prepare, run and read native OpenFOAM, FEniCSx, CalculiX, SU2 or other registered external solver backends through the SolverCase contract.
license: Apache-2.0
---

# pinneapple-native-solver-bridges

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect get_solver and SolverCase/ExternalSolver contracts and actual environment probe for the selected backend.
2. Compose a neutral case using verified solver requirements; prepare and run only within authorized resources.
3. Poll/wait and collect SolverResults with backend/version, field units and failure classifications; mark blocked rather than substituting a missing solver.

## Deliver

Backend capability, case and job state, result provenance, physical checks and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/07-openfoam-fenicsx-calculix-end-to-end.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/contract.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
