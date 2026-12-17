---
name: pinneapple-causal-pinn-training
description: Train temporal PINNs with causal time chunks and validate early-to-late propagation.
license: Apache-2.0
---

# pinneapple-causal-pinn-training

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect CausalPINNTrainer and time partition/weight controls; verify IC/BC and time-dependent residual.
2. Compare causal and baseline budgets on independent time slices, assess late-time error and spurious trivial solutions, inspect weights; do not infer causal correctness from lower training loss.

## Deliver

Time chunks, weighting history, reference/residual per time window and validation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/05_causal_training.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
