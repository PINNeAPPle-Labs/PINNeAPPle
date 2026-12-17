---
name: pinneapple-inverse-problem-builder
description: Build inverse problems from solver results, PINNs, surrogate artifacts or callables and actual measurements.
license: Apache-2.0
---

# pinneapple-inverse-problem-builder

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 22's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use inverse selection.forward/build/check and Observations/Parameter to connect model inputs, outputs, bounds, units and noise.
2. Check all five required inputs and forward model domain; preserve measurement origin.
3. Test prediction at representative parameters and with independent sensors before estimating.

## Deliver

Complete inverse problem specification, forward compatibility, missing inputs and validation plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/22-unified-inverse-api.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/selection.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
