---
name: pinneapple-doe-campaign-planning
description: Plan simulations to cover an admissible parameter space while avoiding duplicate completed runs.
license: Apache-2.0
---

# pinneapple-doe-campaign-planning

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect ParameterSpace and plan_campaign/write_campaign; declare units, bounds, constraints, existing cases and cost budget.
2. Check space-filling coverage and duplicate distance; generate only actual supported case templates, mark proposed vs executed and failed.
3. Request authorization before launching campaign.

## Deliver

DOE case schedule, coverage, duplicates, cost budget and reproducible specs. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/campaign_planner.md` — primary workflow and evidence.
- `src/pinneapple_data/doe/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
