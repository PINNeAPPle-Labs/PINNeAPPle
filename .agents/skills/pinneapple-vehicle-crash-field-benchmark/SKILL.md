---
name: pinneapple-vehicle-crash-field-benchmark
description: Benchmark vehicle surface-pressure and structural crash dynamics field surrogates with geometry holdouts.
license: Apache-2.0
---

# pinneapple-vehicle-crash-field-benchmark

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect fieldbench protocols and the native surface/crash label generators; identify recreation versus official benchmark data.
2. Group geometries, compare static pressure and transient displacement with correct scoring support, energy/contact/erosion reference checks and bootstrap uncertainty.
3. Do not claim official CarBench/CrashBench leaderboard status.

## Deliver

Label provenance and fidelity, per-geometry error/latency, physical failure cases and protocol limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/crash_and_surface_benchmarks.md` — primary workflow and evidence.
- `docs/guides/structural_dynamics.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
