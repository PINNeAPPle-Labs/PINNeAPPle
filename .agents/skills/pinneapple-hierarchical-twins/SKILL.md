---
name: pinneapple-hierarchical-twins
description: Compose multi-rate digital twin components through typed ports with retained evidence.
license: Apache-2.0
---

# pinneapple-hierarchical-twins

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.multiphysics Component/Port/System, declare units, direction, quantities and update rates; verify graph order and incompatible ports.
2. Run bounded co-simulation; conserve interface flux and test schedule/time-step sensitivity.
3. Component approval does not establish system validation.

## Deliver

Composition/wiring contract, state trajectories, conservation/mismatch evidence and system verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/27-hierarchical-and-multiphysics-twins.md` — primary workflow and evidence.
- `src/pinneapple_simulation/multiphysics/components.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
