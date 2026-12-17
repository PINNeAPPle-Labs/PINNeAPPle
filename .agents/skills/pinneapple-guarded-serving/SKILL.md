---
name: pinneapple-guarded-serving
description: Export validated models and design a serving boundary that checks schema, units, applicability and fallback.
license: Apache-2.0
---

# pinneapple-guarded-serving

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 40's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect pp.deploy ONNX/TorchScript export and ServingBoundary/InputSchema/GuardedPredictor contracts.
2. Verify safe reload and inference parity; test valid, invalid, out-of-domain and fallback/abstention cases.
3. Preserve answered/fallback/abstained/rejected status and model version.
4. Do not claim deployment without service test.

## Deliver

Export/parity evidence, schema, query gate tests and deployment scope/limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/40-deployment-and-serving.md` — primary workflow and evidence.
- `src/pinneapple_tools/serving.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
