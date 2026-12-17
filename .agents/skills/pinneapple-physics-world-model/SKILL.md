---
name: pinneapple-physics-world-model
description: Prepare physics-consistent frame datasets and assess world-model or sim-to-real adapter outputs.
license: Apache-2.0
---

# pinneapple-physics-world-model

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect CosmosAdapter, PhysicsVideoDataset, SimToRealAdapter and service configuration; explicitly determine physics fallback vs actual external inference.
2. Preserve frame/time/field units and synthetic origin, verify conservation/consistency and independent trajectory evidence.
3. Never call a generated fallback real telemetry or a remote world model without execution.

## Deliver

Backend/fallback status, frame data provenance and validation results, missing capabilities. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/13_world_model.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
