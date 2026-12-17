---
name: pinneapple-continual-learning
description: Assess catastrophic forgetting, drift and version replacement using independent evidence.
license: Apache-2.0
---

# pinneapple-continual-learning

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use model_lifecycle continual/forgot/replacement with a scored task matrix; unmeasured cells remain missing.
2. Compare candidate to current approved model on every trusted task with metric direction and date, check new-domain/drift evidence.
3. Require fresh approval, do not overwrite champion on unverified retrain.

## Deliver

Forgetting/backward-transfer matrix, candidate comparison, missing evidence and replacement decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/39-continual-learning-and-model-lifecycle.md` — primary workflow and evidence.
- `src/pinneapple_core/model_lifecycle.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
