---
name: pinneapple-football-flow-analysis
description: Reproduce sports-ball flight and compare physics baselines on public tracking data.
license: Apache-2.0
---

# pinneapple-football-flow-analysis

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect documented drag/Magnus/gravity model and dataset terms.
2. Check trajectory sampling and spin assumptions.
3. Compare physical and data-only baselines, including tasks where physics does not improve accuracy.

## Deliver

Trajectory analysis and error bounds. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/football_physics.md` — primary workflow and evidence.
- `docs/guides/near_random_forecasting.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
