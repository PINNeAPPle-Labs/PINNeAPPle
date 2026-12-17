---
name: pinneapple-electric-motor-multiphysics
description: Explore 3D electric motor thermal/electromagnetic surrogate design optimization and verify selected front.
license: Apache-2.0
---

# pinneapple-electric-motor-multiphysics

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect Motor3DDesign/Model, build_dataset, MotorSurrogate3D and verify_front, define current/speed, motor geometry, materials and thermal bounds.
2. Validate torque, losses, temperature and margin on held-out cases; constrain Pareto design and rerun reference on finalists.
3. Label model assumptions and independent evidence.

## Deliver

Design/run IDs, error table, verified feasible front, uncertainty and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/motor3d_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/machines/motor3d/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
