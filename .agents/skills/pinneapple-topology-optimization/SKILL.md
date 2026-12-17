---
name: pinneapple-topology-optimization
description: Run constrained SIMP density topology optimization with filtering/projection and verified sensitivities.
license: Apache-2.0
---

# pinneapple-topology-optimization

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect topology DensityFilter/DesignChain and OC/MMA updates; specify mesh, loads, constraints, volume fraction and material interpolation.
2. Verify gradient via finite differences and convergence, reanalyze final design and check manufacturability outside the optimizer; do not call a density map production CAD.

## Deliver

Objective/volume history, gradient/analysis checks, final candidate and unresolved fabrication constraints. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/topology_optimization.md` — primary workflow and evidence.
- `src/pinneapple_design/topology/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
