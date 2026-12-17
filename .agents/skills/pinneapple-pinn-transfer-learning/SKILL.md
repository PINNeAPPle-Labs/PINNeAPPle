---
name: pinneapple-pinn-transfer-learning
description: Fine-tune PINNs across different physical parameter regimes and compare from-scratch results.
license: Apache-2.0
---

# pinneapple-pinn-transfer-learning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect TransferTrainer/TransferConfig, pretrained artifact identity and compatible outputs/conditions.
2. Choose freeze strategy/layer rates from training/validation only, compare on independent target parameters with equal budget, check source forgetting and physical constraints; do not equate transfer performance with generalized OOD validity.

## Deliver

Source/target domain, transfer config, adaptation/baseline metrics and new validity scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/17_transfer_learning.py` — primary workflow and evidence.
- `docs/program/usage/39-continual-learning-and-model-lifecycle.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
