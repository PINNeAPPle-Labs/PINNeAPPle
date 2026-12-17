---
name: pinneapple-tabular-estimators
description: Train classical tabular engineering regressors and feature pipelines for scalar quantities of interest.
license: Apache-2.0
---

# pinneapple-tabular-estimators

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use TabularEstimator and ColumnSpec/FeaturePipeline; set feature/target order and units, transformations and dimensional groups.
2. Fit preprocessing only on train, compare simple regression/GP/boosting under the same held-out cases, inspect extrapolation and physics checks.
3. Never compare scalar regressors to field-model accuracy without common targets.

## Deliver

Feature/target schema, baseline comparison, held-out errors, uncertainty/applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/estimators.md` — primary workflow and evidence.
- `src/pinneapple_estimators/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
