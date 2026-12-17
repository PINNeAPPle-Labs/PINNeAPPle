---
name: pinneapple-integral-equation-solver
description: Solve Fredholm or Volterra equations with supported PINNeAPPle compiler and independent quadrature references.
license: Apache-2.0
---

# pinneapple-integral-equation-solver

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect fredholm2/volterra2 ProblemSpec and kernel options.
2. Specify interval, kernel, forcing and dimension; check singularity and quadrature assumptions.
3. Compare learned solution with direct Nyström solve and known reference/refinement; retain residual and avoid assuming differential-equation machinery applies.

## Deliver

Equation and kernel, direct baseline, quadrature/refinement and residual/error checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/integral_equations.md` — primary workflow and evidence.
- `src/pinneapple_physics/pinn_solver/compiler/integral_kinds.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
