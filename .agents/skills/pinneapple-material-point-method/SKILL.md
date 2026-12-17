---
name: pinneapple-material-point-method
description: Simulate offline particle/continuum dynamics with MPM material models and checked coupling.
license: Apache-2.0
---

# pinneapple-material-point-method

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect MPMSimulator/MPMState material options, units, particle layout, grid, time step and boundaries.
2. Check mass/momentum/energy as applicable, stability under refinement, material limits and known reference; validate any coupled learned force separately.
3. Report demo vs validated constitutive behavior.

## Deliver

Particle/grid config, convergence/invariant checks and model/coupling applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/15_mpm_simulation.py` — primary workflow and evidence.
- `docs/guides/choosing_a_method.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
