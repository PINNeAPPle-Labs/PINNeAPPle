---
name: pinneapple-field-benchmark
description: Benchmark field architectures on the same independent data, seeds, scoring support and compute budget.
license: Apache-2.0
---

# pinneapple-field-benchmark

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 14's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use fieldbench ExperimentSettings and run_experiment for a valid corpus; fix splits, node subsampling, metrics and time budget before runs.
2. Repeat seeds, compare per-geometry relative L2, spread, latency and footprint; distinguish RSS delta from peak.
3. Do not select on final test or hide stalled rows.

## Deliver

Reproducible experiment config, leaderboard with variance/cost, failures and final-test evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/14-multi-architecture-benchmark.md` — primary workflow and evidence.
- `src/pinneapple_arena/fieldbench/experiment.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
