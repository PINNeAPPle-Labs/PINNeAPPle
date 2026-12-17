---
name: pinneapple-distributed-compute
description: Probe local or remote compute targets and array backends before distributing Physics AI work.
license: Apache-2.0
---

# pinneapple-distributed-compute

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 38's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect pp.compute.Compute.select, worker probe, limits and remote authorization.
2. Distinguish target location from PyTorch/JAX/Warp engine; check available CPU/GPU/resources and actual environment on the requested worker.
3. Refuse unavailable targets rather than falling back silently; do not allocate cloud resources without approval.

## Deliver

Target/backend availability, resource limits, authorized job statuses and observed runtime. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/38-distributed-computing.md` — primary workflow and evidence.
- `src/pinneapple_tools/remote.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
