---
name: pinneapple-hamiltonian-neural-ode
description: Compare Hamiltonian and plain Neural ODE dynamics against conserved-energy reference trajectories.
license: Apache-2.0
---

# pinneapple-hamiltonian-neural-ode

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the molecular-dynamics example, state vector, integrator and time step.
2. Train on independent sampled trajectories/states with fixed budget, integrate fresh initial states and compare to velocity-Verlet or suitable reference; check energy drift and divergence rather than loss alone.

## Deliver

State/dynamics contract, equal-budget comparison, energy drift and trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/09_neural_ode_molecular_dynamics.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
