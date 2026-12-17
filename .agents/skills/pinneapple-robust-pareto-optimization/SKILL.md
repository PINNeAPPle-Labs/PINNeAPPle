---
name: pinneapple-robust-pareto-optimization
description: Search designs under surrogate uncertainty and reliability constraints.
license: Apache-2.0
---

# pinneapple-robust-pareto-optimization

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `RobustSolution`, `mean_plus_k_sigma`, `chance_constrained`, `reliability_based`, `verify_robust` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Inspect mean-plus-sigma, chance and reliability formulations.
2. Calibrate uncertainty and independently verify feasible candidates.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_design/design_optimizer/robust.py` — primary implementation and contract.
- `src/pinneapple_design/README.md` — package entry point: what it exposes and in what order to read it.
- `AGENTS.md` — repository conventions and evidence requirements.
