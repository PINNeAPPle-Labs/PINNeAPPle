---
name: pinneapple-continual-learning
description: Assess catastrophic forgetting, drift and version replacement using independent evidence.
license: Apache-2.0
---

# pinneapple-continual-learning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 39's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use model_lifecycle continual/forgot/replacement with a scored task matrix; unmeasured cells remain missing.
2. Compare candidate to current approved model on every trusted task with metric direction and date, check new-domain/drift evidence.
3. Require fresh approval, do not overwrite champion on unverified retrain.

## Deliver

Forgetting/backward-transfer matrix, candidate comparison, missing evidence and replacement decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/39-continual-learning-and-model-lifecycle.md` — primary workflow and evidence.
- `src/pinneapple_core/model_lifecycle.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
