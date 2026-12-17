---
name: pinneapple-design-space-exploration
description: Explore design space with DOE, global sensitivity, Pareto feasibility and objective constraints.
license: Apache-2.0
---

# pinneapple-design-space-exploration

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use DesignStudy/run_study with explicit bounds, units, objectives, evaluator and budget.
2. Distinguish measured simulator values from surrogate estimates, inspect sensitivity variance and infeasible/unknown rows.
3. Re-evaluate selected feasible front candidates on the reference and report ranking uncertainty.

## Deliver

Design table, Sobol/Pareto results, source and feasibility tags, reference confirmations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/35-design-space-exploration.md` — primary workflow and evidence.
- `src/pinneapple_analysis/design_study/spec.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
