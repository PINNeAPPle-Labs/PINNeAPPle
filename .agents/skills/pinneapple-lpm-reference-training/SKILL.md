---
name: pinneapple-lpm-reference-training
description: Train the fixed-topology LPM campaign reference surrogate.
license: Apache-2.0
---

# pinneapple-lpm-reference-training

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect fit and predict.
2. Require successful train/val/test samples with identical topology.
3. Normalize from training samples and compare held-out RMSE, MAE and relative L2.
4. Report variable-mesh limitation.

Inspect the actual source definitions for `fit`, `predict` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Reference checkpoint and held-out metrics. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/training.py` — primary implementation to inspect.
- `src/pinneapple/lpm/models.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
