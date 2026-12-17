---
name: pinneapple-les-subgrid-closures
description: Compare documented Smagorinsky, dynamic Smagorinsky and WALE subgrid closure residual formulations.
license: Apache-2.0
---

# pinneapple-les-subgrid-closures

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect residual and closure interfaces, filter scale, grid/molecular viscosity, wall treatment and velocity gradients.
2. Evaluate on identical fields and filter scales; compare known reference or LES data, check nonnegative/physical eddy viscosity where appropriate and residuals.
3. Do not certify fully resolved turbulence from modeled closure.

## Deliver

Closure assumptions, measured residuals and comparison, validation scope and unresolved physics. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/les_closures.md` — primary workflow and evidence.
- `docs/guides/openfoam_numerical_limits.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
