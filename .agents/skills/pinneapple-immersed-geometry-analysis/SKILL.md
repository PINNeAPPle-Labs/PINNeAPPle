---
name: pinneapple-immersed-geometry-analysis
description: Solve heat or elasticity on SDF/voxel/STL geometry with immersed finite-cell methods.
license: Apache-2.0
---

# pinneapple-immersed-geometry-analysis

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect immersed discretization, BC and solver options; check geometry closure/unit, cut cell integration, resolution and material.
2. Compare to conforming FEM/analytic references under refinement and check energy/equilibrium, especially cut regions.
3. Report regime and physics coverage limitations.

## Deliver

Immersed problem/discretization, reference and convergence metrics, energy/boundary check results. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/immersed_analysis.md` — primary workflow and evidence.
- `src/pinneapple_simulation/immersed/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
