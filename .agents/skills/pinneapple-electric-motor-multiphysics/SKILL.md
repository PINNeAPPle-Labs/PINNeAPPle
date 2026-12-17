---
name: pinneapple-electric-motor-multiphysics
description: Explore 3D electric motor thermal/electromagnetic surrogate design optimization and verify selected front.
license: Apache-2.0
---

# pinneapple-electric-motor-multiphysics

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect Motor3DDesign/Model, build_dataset, MotorSurrogate3D and verify_front, define current/speed, motor geometry, materials and thermal bounds.
2. Validate torque, losses, temperature and margin on held-out cases; constrain Pareto design and rerun reference on finalists.
3. Label model assumptions and independent evidence.

## Deliver

Design/run IDs, error table, verified feasible front, uncertainty and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/motor3d_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/machines/motor3d/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
