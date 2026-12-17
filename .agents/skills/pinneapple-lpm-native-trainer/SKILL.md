---
name: pinneapple-lpm-native-trainer
description: Connect LPM campaign records to the native PINNeAPPle Trainer.
license: Apache-2.0
---

# pinneapple-lpm-native-trainer

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect fit_native, Trainer and TrainConfig.
2. Check sample node count and configured mesh topology, including CFD-only 2D FNO.
3. Fit preprocessing on training data and evaluate held-out samples.

Inspect the actual source definitions for `fit_native` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Native Trainer configuration, checkpoint and measured metrics. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/native_training.py` — primary implementation to inspect.
- `src/pinneapple/lpm/models.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
