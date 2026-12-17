---
name: pinneapple-integral-equation-solver
description: Solve Fredholm or Volterra equations with supported PINNeAPPle compiler and independent quadrature references.
license: Apache-2.0
---

# pinneapple-integral-equation-solver

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect fredholm2/volterra2 ProblemSpec and kernel options.
2. Specify interval, kernel, forcing and dimension; check singularity and quadrature assumptions.
3. Compare learned solution with direct Nyström solve and known reference/refinement; retain residual and avoid assuming differential-equation machinery applies.

## Deliver

Equation and kernel, direct baseline, quadrature/refinement and residual/error checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/integral_equations.md` — primary workflow and evidence.
- `src/pinneapple_physics/pinn_solver/compiler/integral_kinds.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
