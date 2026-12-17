---
name: pinneapple-causal-pinn-training
description: Train temporal PINNs with causal time chunks and validate early-to-late propagation.
license: Apache-2.0
---

# pinneapple-causal-pinn-training

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect CausalPINNTrainer and time partition/weight controls; verify IC/BC and time-dependent residual.
2. Compare causal and baseline budgets on independent time slices, assess late-time error and spurious trivial solutions, inspect weights; do not infer causal correctness from lower training loss.

## Deliver

Time chunks, weighting history, reference/residual per time window and validation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/05_causal_training.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
