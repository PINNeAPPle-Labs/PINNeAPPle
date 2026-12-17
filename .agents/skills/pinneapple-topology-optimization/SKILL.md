---
name: pinneapple-topology-optimization
description: Run constrained SIMP density topology optimization with filtering/projection and verified sensitivities.
license: Apache-2.0
---

# pinneapple-topology-optimization

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect topology DensityFilter/DesignChain and OC/MMA updates; specify mesh, loads, constraints, volume fraction and material interpolation.
2. Verify gradient via finite differences and convergence, reanalyze final design and check manufacturability outside the optimizer; do not call a density map production CAD.

## Deliver

Objective/volume history, gradient/analysis checks, final candidate and unresolved fabrication constraints. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/topology_optimization.md` — primary workflow and evidence.
- `src/pinneapple_design/topology/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
