---
name: pinneapple-football-flow-analysis
description: Reproduce sports-ball flight and compare physics baselines on public tracking data.
license: Apache-2.0
---

# pinneapple-football-flow-analysis

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect documented drag/Magnus/gravity model and dataset terms.
2. Check trajectory sampling and spin assumptions.
3. Compare physical and data-only baselines, including tasks where physics does not improve accuracy.

## Deliver

Trajectory analysis and error bounds. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/football_physics.md` — primary workflow and evidence.
- `docs/guides/near_random_forecasting.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
