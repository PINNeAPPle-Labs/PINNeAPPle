---
name: pinneapple-native-solver-bridges
description: Prepare, run and read native OpenFOAM, FEniCSx, CalculiX, SU2 or other registered external solver backends through the SolverCase contract.
license: Apache-2.0
---

# pinneapple-native-solver-bridges

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 07's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect get_solver and SolverCase/ExternalSolver contracts and actual environment probe for the selected backend.
2. Compose a neutral case using verified solver requirements; prepare and run only within authorized resources.
3. Poll/wait and collect SolverResults with backend/version, field units and failure classifications; mark blocked rather than substituting a missing solver.

## Deliver

Backend capability, case and job state, result provenance, physical checks and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/07-openfoam-fenicsx-calculix-end-to-end.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/contract.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
