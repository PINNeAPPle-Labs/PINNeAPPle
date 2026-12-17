---
name: pinneapple-direct-surrogate-api
description: Construct, train and persist a supported model directly through pp.surrogate using its representation contract.
license: Apache-2.0
---

# pinneapple-direct-surrogate-api

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 12's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect Representation and compatibility before build; select a model by actual input kind, shape and output fields.
2. Train/evaluate with a real split and checked batches, run predict, save/load and export where supported; compare restored/exported outputs.
3. Synthetic smoke tensors demonstrate interface only, not accuracy.

## Deliver

Model contract, train/test evidence, checkpoint and export parity, actual limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/12-unified-surrogate-api.md` — primary workflow and evidence.
- `src/pinneapple_neural/surrogate_interface.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
