---
name: pinneapple-mujoco-robot-rollouts
description: Generate checked offline MuJoCo robot/physical-system trajectories for Physical AI data.
license: Apache-2.0
---

# pinneapple-mujoco-robot-rollouts

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect supported MuJoCo version and Runner/RobotSim contract; use authorized model assets and explicit units/state/action bounds.
2. Run short simulations and analytic/energy/contact checks, export trajectories with version and IDs.
3. Separate independent rollouts for training/test, keep real robot control disabled.

## Deliver

Model/trajectory provenance, batch split and physical checks, backend/version blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/mujoco.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/mujoco/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
