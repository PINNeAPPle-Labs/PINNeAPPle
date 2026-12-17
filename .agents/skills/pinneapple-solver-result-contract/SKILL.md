---
name: pinneapple-solver-result-contract
description: Consume and compare PINNeAPPle Solution objects, result contracts, execution budgets and cancellation.
license: Apache-2.0
---

# pinneapple-solver-result-contract

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 06's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use pp.solve with a supported method and inspect the Solution contract/check/describe, rather than treating output as a dict.
2. Verify coordinate shape/order and solution metadata; compare predictions at identical points/units against a reference.
3. For longer jobs review execution Control/Token limits and retain outcome/checkpoints, not partial values as success.

## Deliver

Solver result contract, method, query points, method comparison and execution evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/06-unified-solver-api.md` — primary workflow and evidence.
- `src/pinneapple_physics/solving.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
