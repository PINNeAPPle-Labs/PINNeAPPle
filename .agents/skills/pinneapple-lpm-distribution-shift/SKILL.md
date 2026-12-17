---
name: pinneapple-lpm-distribution-shift
description: Assess LPM external distribution shift using validation-only SHIFT corpora.
license: Apache-2.0
---

# pinneapple-lpm-distribution-shift

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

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
- `src/pinneapple_neural/lpm_stages/card.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
