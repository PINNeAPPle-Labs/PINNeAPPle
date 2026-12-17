---
name: pinneapple-mujoco-robot-rollouts
description: Generate checked offline MuJoCo robot/physical-system trajectories for Physical AI data.
license: Apache-2.0
---

# pinneapple-mujoco-robot-rollouts

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect supported MuJoCo version and Runner/RobotSim contract; use authorized model assets and explicit units/state/action bounds.
2. Run short simulations and analytic/energy/contact checks, export trajectories with version and IDs.
3. Separate independent rollouts for training/test, keep real robot control disabled.

## Deliver

Model/trajectory provenance, batch split and physical checks, backend/version blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/mujoco.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/mujoco/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
