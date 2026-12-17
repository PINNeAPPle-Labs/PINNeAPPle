---
name: pinneapple-lpm-solver-execution
description: Run authorized external LPM solver commands with logs and timeout.
license: Apache-2.0
---

# pinneapple-lpm-solver-execution

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect checked and solver executable availability.
2. Pass verified arguments without shell interpolation in an isolated case directory.
3. Preserve stdout, stderr and timeout or exit failures.

Inspect the actual source definitions for `checked` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Solver command provenance and execution status. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/execution.py` — primary implementation to inspect.
- `src/pinneapple/lpm/pipeline.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
