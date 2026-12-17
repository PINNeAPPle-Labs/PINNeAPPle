---
name: pinneapple-identifiability-analysis
description: Test identifiability before inverse calibration.
license: Apache-2.0
---

# pinneapple-identifiability-analysis

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Specify unknown parameters, observations and noise.
2. Examine sensitivity rank or posterior degeneracy.
3. Compare synthetic recovery and held-out observations.

## Deliver

Identifiability findings and calibration bounds. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/identifiability_calibration_inversion.md` — primary workflow and evidence.
- `docs/guides/parameter_recovery.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
