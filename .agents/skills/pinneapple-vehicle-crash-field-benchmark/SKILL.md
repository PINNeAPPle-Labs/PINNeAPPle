---
name: pinneapple-vehicle-crash-field-benchmark
description: Benchmark vehicle surface-pressure and structural crash dynamics field surrogates with geometry holdouts.
license: Apache-2.0
---

# pinneapple-vehicle-crash-field-benchmark

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect fieldbench protocols and the native surface/crash label generators; identify recreation versus official benchmark data.
2. Group geometries, compare static pressure and transient displacement with correct scoring support, energy/contact/erosion reference checks and bootstrap uncertainty.
3. Do not claim official CarBench/CrashBench leaderboard status.

## Deliver

Label provenance and fidelity, per-geometry error/latency, physical failure cases and protocol limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/crash_and_surface_benchmarks.md` — primary workflow and evidence.
- `docs/guides/structural_dynamics.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
