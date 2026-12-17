---
name: pinneapple-les-subgrid-closures
description: Compare documented Smagorinsky, dynamic Smagorinsky and WALE subgrid closure residual formulations.
license: Apache-2.0
---

# pinneapple-les-subgrid-closures

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect residual and closure interfaces, filter scale, grid/molecular viscosity, wall treatment and velocity gradients.
2. Evaluate on identical fields and filter scales; compare known reference or LES data, check nonnegative/physical eddy viscosity where appropriate and residuals.
3. Do not certify fully resolved turbulence from modeled closure.

## Deliver

Closure assumptions, measured residuals and comparison, validation scope and unresolved physics. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/les_closures.md` — primary workflow and evidence.
- `docs/guides/openfoam_numerical_limits.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
