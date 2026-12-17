---
name: pinneapple-fluidsbench-leaderboard-mapping
description: Map local evaluation results to benchmark leaderboard definitions.
license: Apache-2.0
---

# pinneapple-fluidsbench-leaderboard-mapping

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Match exact task and split to published map.
2. Reproduce required metrics and aggregation.
3. Label incomparable tasks and missing public submissions.

## Deliver

Comparable metric table and caveats. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/fluidsbench_leaderboard_map.md` — primary workflow and evidence.
- `docs/guides/fluidsbench_datasets.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
