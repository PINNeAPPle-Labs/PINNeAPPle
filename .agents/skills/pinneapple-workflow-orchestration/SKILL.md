---
name: pinneapple-workflow-orchestration
description: Build restartable typed execution DAGs with caching, retry, cancellation and provenance.
license: Apache-2.0
---

# pinneapple-workflow-orchestration

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 37's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect Workflow/Step and WorkflowRunner/typed outputs, specify dependency inputs and hashes; validate DAG and outputs before run.
2. Preserve attempt logs, step identities, retries and blocked statuses.
3. Resume using verified cache; invalidate changed inputs and never treat cached wrong outputs as valid.

## Deliver

Workflow spec, DAG hash, step statuses/artifact checks and replay/resume evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/37-workflow-orchestration.md` — primary workflow and evidence.
- `src/pinneapple_core/workflows/dag.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
