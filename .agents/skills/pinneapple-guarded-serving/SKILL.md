---
name: pinneapple-guarded-serving
description: Export validated models and design a serving boundary that checks schema, units, applicability and fallback.
license: Apache-2.0
---

# pinneapple-guarded-serving

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
