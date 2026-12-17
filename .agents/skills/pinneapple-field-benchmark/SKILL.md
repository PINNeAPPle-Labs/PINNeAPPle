---
name: pinneapple-field-benchmark
description: Benchmark field architectures on the same independent data, seeds, scoring support and compute budget.
license: Apache-2.0
---

# pinneapple-field-benchmark

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use fieldbench ExperimentSettings and run_experiment for a valid corpus; fix splits, node subsampling, metrics and time budget before runs.
2. Repeat seeds, compare per-geometry relative L2, spread, latency and footprint; distinguish RSS delta from peak.
3. Do not select on final test or hide stalled rows.

## Deliver

Reproducible experiment config, leaderboard with variance/cost, failures and final-test evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/14-multi-architecture-benchmark.md` — primary workflow and evidence.
- `src/pinneapple_arena/fieldbench/experiment.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
