---
name: pinneapple-amortized-posterior-inference
description: Fit a mixture-density network for repeated inverse problems.
license: Apache-2.0
---

# pinneapple-amortized-posterior-inference

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `MDN`, `fit_mdn`, `hdi`, `posterior_coverage` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Specify simulator, prior and observations.
2. Split independent simulation cases and assess posterior coverage on them.
3. Reject out-of-prior inputs and retain multimodality.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_analysis/inverse_problems/amortized.py` — primary implementation and contract.
- `src/pinneapple_analysis/cost/equal_budget.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions and evidence requirements.
