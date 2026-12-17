---
name: pinneapple-industrial-closed-loop
description: Compose a verified industrial optimization/surrogate workflow from catalog and trusted reference solver.
license: Apache-2.0
---

# pinneapple-industrial-closed-loop

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect industrial catalog lexical recommendations and closed_loop contract.
2. Confirm actual matched flow, baseline solver and required checks; time and grade the baseline before recommendation, solve selected candidate again with trusted reference.
3. Report missing domain adapter, blocked flow or unexecuted gate.

## Deliver

Flow/reference identities, baseline and candidate evidence, scope and decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/industrial_closed_loop.md` — primary workflow and evidence.
- `src/pinneapple_core/workflows/industrial.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
