---
name: pinneapple-geometry-conditioned-surrogate
description: Assess field surrogate generalization to unseen shapes and out-of-range geometry parameters.
license: Apache-2.0
---

# pinneapple-geometry-conditioned-surrogate

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the geometry-conditioned benchmark and representation; hold out whole shape IDs and separate in-box and out-of-box geometries.
2. Use identical scoring support, per-body relative errors and ranking flips; compare seeds and baselines, report worst case and never equate unseen geometry with all geometries.

## Deliver

Geometry partitions, per-shape/aggregate errors, ranking agreement and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geometry_conditioned_surrogate.md` — primary workflow and evidence.
- `benchmarks/geometry_conditioned_surrogate.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
