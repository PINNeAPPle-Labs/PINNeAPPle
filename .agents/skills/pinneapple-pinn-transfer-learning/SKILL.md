---
name: pinneapple-pinn-transfer-learning
description: Fine-tune PINNs across different physical parameter regimes and compare from-scratch results.
license: Apache-2.0
---

# pinneapple-pinn-transfer-learning

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect TransferTrainer/TransferConfig, pretrained artifact identity and compatible outputs/conditions.
2. Choose freeze strategy/layer rates from training/validation only, compare on independent target parameters with equal budget, check source forgetting and physical constraints; do not equate transfer performance with generalized OOD validity.

## Deliver

Source/target domain, transfer config, adaptation/baseline metrics and new validity scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/17_transfer_learning.py` — primary workflow and evidence.
- `docs/program/usage/39-continual-learning-and-model-lifecycle.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
