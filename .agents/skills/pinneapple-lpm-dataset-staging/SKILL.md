---
name: pinneapple-lpm-dataset-staging
description: Stage LPM datasets for downstream fitting.
license: Apache-2.0
---

# pinneapple-lpm-dataset-staging

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect stage data contracts and outputs.
2. Validate case identity, field alignment and split metadata.
3. Verify a small staged dataset before batch use.

Inspect the actual source definitions for `generate_dataset`, `extend_dataset`, `load_dataset` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Dataset stage artifacts and rejection reasons. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_neural/lpm_stages/dataset.py` — primary implementation to inspect.
- `src/pinneapple_neural/lpm_stages/validity.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
