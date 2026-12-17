---
name: pinneapple-structural-dynamics
description: Verify transient mass-spring-damper or modal response from numerical, learned and measured references.
license: Apache-2.0
---

# pinneapple-structural-dynamics

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect mechanical Newmark/RK4 and VeriPhysics structural_dynamics.verify; set mass, stiffness, damping, loading, initial conditions, units and time steps.
2. Compare analytic and independent integrator trajectory/energy and identify parameters only if observable.
3. Keep synthetic and experimental data separate.

## Deliver

Response traces, reference errors and stability/energy evidence, identifiable parameters and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/structural_dynamics.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/structural_dynamics.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
