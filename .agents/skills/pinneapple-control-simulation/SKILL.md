---
name: pinneapple-control-simulation
description: Analyze and tune simulated feedback loops using stability, controllability, margins and reference trajectories.
license: Apache-2.0
---

# pinneapple-control-simulation

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use equilibrium, linearize, stability, controllability and PID/simulate_loop for the documented dynamic model.
2. Declare model and actuator limits, disturbances and sample period; check loop eigenvalues and margins, saturation, perturbation robustness and held-out simulation.
3. Keep real equipment control disabled.

## Deliver

Model and loop design, stability/margins, simulation test matrix and unvalidated operating conditions. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/control_engineering.md` — primary workflow and evidence.
- `src/pinneapple_systems/control/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
