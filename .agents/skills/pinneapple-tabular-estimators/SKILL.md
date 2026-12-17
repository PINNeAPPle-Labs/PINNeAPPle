---
name: pinneapple-tabular-estimators
description: Train classical tabular engineering regressors and feature pipelines for scalar quantities of interest.
license: Apache-2.0
---

# pinneapple-tabular-estimators

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use TabularEstimator and ColumnSpec/FeaturePipeline; set feature/target order and units, transformations and dimensional groups.
2. Fit preprocessing only on train, compare simple regression/GP/boosting under the same held-out cases, inspect extrapolation and physics checks.
3. Never compare scalar regressors to field-model accuracy without common targets.

## Deliver

Feature/target schema, baseline comparison, held-out errors, uncertainty/applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/estimators.md` — primary workflow and evidence.
- `src/pinneapple_estimators/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
