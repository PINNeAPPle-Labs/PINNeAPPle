---
name: pinneapple-scale-aware-ensembles
description: Assess scale-aware ensemble predictions.
license: Apache-2.0
---

# pinneapple-scale-aware-ensembles

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Define spatial or temporal scales and member models.
2. Inspect documented ensemble combination.
3. Assess per-scale errors, spread and calibration on unseen cases.

## Deliver

Scale-conditioned ensemble evaluation. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/scale_aware_ensembles.md` — primary workflow and evidence.
- `src/pinneapple_physics/multiscale/__init__.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
