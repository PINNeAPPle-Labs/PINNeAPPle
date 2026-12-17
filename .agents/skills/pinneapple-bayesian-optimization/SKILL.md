---
name: pinneapple-bayesian-optimization
description: Optimize expensive engineering objectives with bounded Bayesian optimization and measured reference-call budget.
license: Apache-2.0
---

# pinneapple-bayesian-optimization

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.BayesianOptimizer and objective/bounds/seed; compare a simple DOE/random baseline at equal evaluation counts.
2. Track every expensive call, feasible constraints, acquisition decisions and target attainment; verify final design on the reference and report incomplete exploration.

## Deliver

Evaluation history, measured best feasible candidate, budget and reference check. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/bayesian_optimization.md` — primary workflow and evidence.
- `src/pinneapple_analysis/bayesopt.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
