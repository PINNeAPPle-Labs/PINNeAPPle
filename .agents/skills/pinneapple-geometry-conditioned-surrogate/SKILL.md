---
name: pinneapple-geometry-conditioned-surrogate
description: Assess field surrogate generalization to unseen shapes and out-of-range geometry parameters.
license: Apache-2.0
---

# pinneapple-geometry-conditioned-surrogate

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the geometry-conditioned benchmark and representation; hold out whole shape IDs and separate in-box and out-of-box geometries.
2. Use identical scoring support, per-body relative errors and ranking flips; compare seeds and baselines, report worst case and never equate unseen geometry with all geometries.

## Deliver

Geometry partitions, per-shape/aggregate errors, ranking agreement and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geometry_conditioned_surrogate.md` — primary workflow and evidence.
- `benchmarks/geometry_conditioned_surrogate.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
