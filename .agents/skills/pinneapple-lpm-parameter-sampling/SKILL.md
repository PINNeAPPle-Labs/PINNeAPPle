---
name: pinneapple-lpm-parameter-sampling
description: Sample and fingerprint LPM campaign parameter points reproducibly.
license: Apache-2.0
---

# pinneapple-lpm-parameter-sampling

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect designs and assign_splits.
2. Reject overlapping geometry/physics keys and invalid bounds, use the configured seed.
3. Verify train/val/test assignment and audit geometry-level separation if repeated geometries are present.

Inspect the actual source definitions for `fingerprint`, `designs`, `assign_splits` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Sampling manifest and coverage report. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/sampling.py` — primary implementation to inspect.
- `src/pinneapple/lpm/schema.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
