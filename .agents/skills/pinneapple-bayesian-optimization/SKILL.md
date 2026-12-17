---
name: pinneapple-bayesian-optimization
description: Optimize expensive engineering objectives with bounded Bayesian optimization and measured reference-call budget.
license: Apache-2.0
---

# pinneapple-bayesian-optimization

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pp.BayesianOptimizer and objective/bounds/seed; compare a simple DOE/random baseline at equal evaluation counts.
2. Track every expensive call, feasible constraints, acquisition decisions and target attainment; verify final design on the reference and report incomplete exploration.

## Deliver

Evaluation history, measured best feasible candidate, budget and reference check. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/bayesian_optimization.md` — primary workflow and evidence.
- `src/pinneapple_analysis/bayesopt.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
