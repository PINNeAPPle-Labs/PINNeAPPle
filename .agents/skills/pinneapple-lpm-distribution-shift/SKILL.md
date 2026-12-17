---
name: pinneapple-lpm-distribution-shift
description: Assess LPM external distribution shift using validation-only SHIFT corpora.
license: Apache-2.0
---

# pinneapple-lpm-distribution-shift

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect dataset, open_sample and licensing/validation-use guards.
2. Verify authorization and permitted use before any downloads.
3. Do not train or tune on held-out SHIFT shapes, and do not make commercial claims from restricted data.
4. Compare external reference errors and report unavailable samples.

Inspect the actual source definitions for `ShiftDataset`, `dataset`, `ShiftDataMissing`, `Sample`, `open_sample` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Shift measurements and applicability implications. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_neural/lpm_stages/shift.py` — primary implementation to inspect.
- `src/pinneapple_neural/lpm_stages/card.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
