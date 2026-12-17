---
name: pinneapple-physics-world-model
description: Prepare physics-consistent frame datasets and assess world-model or sim-to-real adapter outputs.
license: Apache-2.0
---

# pinneapple-physics-world-model

**Route** — any production or client use needs `pinneapple-veriphysics` and the *benchmarks* skills first.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect CosmosAdapter, PhysicsVideoDataset, SimToRealAdapter and service configuration; explicitly determine physics fallback vs actual external inference.
2. Preserve frame/time/field units and synthetic origin, verify conservation/consistency and independent trajectory evidence.
3. Never call a generated fallback real telemetry or a remote world model without execution.

## Deliver

Backend/fallback status, frame data provenance and validation results, missing capabilities. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/13_world_model.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
