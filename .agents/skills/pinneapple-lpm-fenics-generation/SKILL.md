---
name: pinneapple-lpm-fenics-generation
description: Generate linear-elastic cantilever data for LPM training with legacy FEniCS.
license: Apache-2.0
---

# pinneapple-lpm-fenics-generation

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect run and embedded dolfin script.
2. Confirm legacy FEniCS 2019 runtime rather than assuming FEniCSx works.
3. Verify fixed face, traction and material assumptions, then compare extracted displacement fields and convergence.

Inspect the actual source definitions for `sigma`, `Tip`, `run` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

FEniCS case evidence and numerical limits. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/fenics.py` — primary implementation to inspect.
- `src/pinneapple/lpm/schema.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
