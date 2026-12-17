---
name: pinneapple-control-simulation
description: Analyze and tune simulated feedback loops using stability, controllability, margins and reference trajectories.
license: Apache-2.0
---

# pinneapple-control-simulation

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use equilibrium, linearize, stability, controllability and PID/simulate_loop for the documented dynamic model.
2. Declare model and actuator limits, disturbances and sample period; check loop eigenvalues and margins, saturation, perturbation robustness and held-out simulation.
3. Keep real equipment control disabled.

## Deliver

Model and loop design, stability/margins, simulation test matrix and unvalidated operating conditions. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/control_engineering.md` — primary workflow and evidence.
- `src/pinneapple_systems/control/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
