---
name: pinneapple-active-learning
description: Choose next expensive simulations using adaptive acquisitions, stop rules and multi-fidelity evidence.
license: Apache-2.0
---

# pinneapple-active-learning

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use adaptive_sampling adapt with protected holdout, declared bounds, budget and acquisition requirements.
2. Track uncertainty/error/residual/diversity signals and evaluation history; never query protected test cases.
3. Label source fidelity and use same-fidelity comparisons or explicit multi-fidelity calibration.
4. Stop when budget/rule reached.

## Deliver

Acquisition and budget log, protected split, selected design rationale and post-update validation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/36-active-learning-and-multi-fidelity.md` — primary workflow and evidence.
- `src/pinneapple_data/adaptive_sampling.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
