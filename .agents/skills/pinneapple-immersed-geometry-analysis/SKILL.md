---
name: pinneapple-immersed-geometry-analysis
description: Solve heat or elasticity on SDF/voxel/STL geometry with immersed finite-cell methods.
license: Apache-2.0
---

# pinneapple-immersed-geometry-analysis

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect immersed discretization, BC and solver options; check geometry closure/unit, cut cell integration, resolution and material.
2. Compare to conforming FEM/analytic references under refinement and check energy/equilibrium, especially cut regions.
3. Report regime and physics coverage limitations.

## Deliver

Immersed problem/discretization, reference and convergence metrics, energy/boundary check results. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/immersed_analysis.md` — primary workflow and evidence.
- `src/pinneapple_simulation/immersed/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
