---
name: pinneapple-lpm-native-trainer
description: Connect LPM campaign records to the native PINNeAPPle Trainer.
license: Apache-2.0
---

# pinneapple-lpm-native-trainer

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect fit_native, Trainer and TrainConfig.
2. Check sample node count and configured mesh topology, including CFD-only 2D FNO.
3. Fit preprocessing on training data and evaluate held-out samples.

Inspect the actual source definitions for `fit_native` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Native Trainer configuration, checkpoint and measured metrics. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/native_training.py` — primary implementation to inspect.
- `src/pinneapple/lpm/models.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
