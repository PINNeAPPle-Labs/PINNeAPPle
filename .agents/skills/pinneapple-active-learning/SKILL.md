---
name: pinneapple-active-learning
description: Choose next expensive simulations using adaptive acquisitions, stop rules and multi-fidelity evidence.
license: Apache-2.0
---

# pinneapple-active-learning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 36's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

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
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
