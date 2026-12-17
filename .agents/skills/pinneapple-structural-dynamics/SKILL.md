---
name: pinneapple-structural-dynamics
description: Verify transient mass-spring-damper or modal response from numerical, learned and measured references.
license: Apache-2.0
---

# pinneapple-structural-dynamics

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect mechanical Newmark/RK4 and VeriPhysics structural_dynamics.verify; set mass, stiffness, damping, loading, initial conditions, units and time steps.
2. Compare analytic and independent integrator trajectory/energy and identify parameters only if observable.
3. Keep synthetic and experimental data separate.

## Deliver

Response traces, reference errors and stability/energy evidence, identifiable parameters and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/structural_dynamics.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/structural_dynamics.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
