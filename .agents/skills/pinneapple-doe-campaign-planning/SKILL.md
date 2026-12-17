---
name: pinneapple-doe-campaign-planning
description: Plan simulations to cover an admissible parameter space while avoiding duplicate completed runs.
license: Apache-2.0
---

# pinneapple-doe-campaign-planning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect ParameterSpace and plan_campaign/write_campaign; declare units, bounds, constraints, existing cases and cost budget.
2. Check space-filling coverage and duplicate distance; generate only actual supported case templates, mark proposed vs executed and failed.
3. Request authorization before launching campaign.

## Deliver

DOE case schedule, coverage, duplicates, cost budget and reproducible specs. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/campaign_planner.md` — primary workflow and evidence.
- `src/pinneapple_data/doe/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
