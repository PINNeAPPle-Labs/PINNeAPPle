---
name: pinneapple-lpm-solver-execution
description: Run authorized external LPM solver commands with logs and timeout.
license: Apache-2.0
---

# pinneapple-lpm-solver-execution

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect checked and solver executable availability.
2. Pass verified arguments without shell interpolation in an isolated case directory.
3. Preserve stdout, stderr and timeout or exit failures.

Inspect the actual source definitions for `checked` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Solver command provenance and execution status. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/execution.py` — primary implementation to inspect.
- `src/pinneapple/lpm/pipeline.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
