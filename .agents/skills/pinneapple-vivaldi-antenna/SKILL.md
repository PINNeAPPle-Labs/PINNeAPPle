---
name: pinneapple-vivaldi-antenna
description: Evaluate parametric Vivaldi antenna designs with external electromagnetic FEM, surrogate and verified design constraints.
license: Apache-2.0
---

# pinneapple-vivaldi-antenna

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect antenna bounds/ava/runner/checks modules and EMerge installation; set frequencies, polarization, dimensions, reference conditions and target.
2. Check S-parameters, gain, passivity, dimensions and mesh convergence per row; compare independent variants, recheck selected designs with the solver.
3. Label missing runs.

## Deliver

Verified design candidates, frequency sweep, checks, held-out errors, solver evidence and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/antenna_design.md` — primary workflow and evidence.
- `examples/use_cases/antennas/vivaldi_2to4ghz.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
