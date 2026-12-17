---
name: pinneapple-hamiltonian-neural-ode
description: Compare Hamiltonian and plain Neural ODE dynamics against conserved-energy reference trajectories.
license: Apache-2.0
---

# pinneapple-hamiltonian-neural-ode

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the molecular-dynamics example, state vector, integrator and time step.
2. Train on independent sampled trajectories/states with fixed budget, integrate fresh initial states and compare to velocity-Verlet or suitable reference; check energy drift and divergence rather than loss alone.

## Deliver

State/dynamics contract, equal-budget comparison, energy drift and trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/09_neural_ode_molecular_dynamics.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
