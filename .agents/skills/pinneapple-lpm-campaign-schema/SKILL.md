---
name: pinneapple-lpm-campaign-schema
description: Validate a strict LPM campaign configuration.
license: Apache-2.0
---

# pinneapple-lpm-campaign-schema

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect Campaign.load and validation rules.
2. Check current supported cavity2d CFD/OpenFOAM and cantilever3d structural pairings before choosing one.
3. Reject unsupported geometry, split or training settings.

Inspect the actual source definitions for `CampaignValidationError`, `Campaign` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Validated campaign and unsupported combinations. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/schema.py` — primary implementation to inspect.
- `src/pinneapple/lpm/README.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
