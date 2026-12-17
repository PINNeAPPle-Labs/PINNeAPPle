---
name: pinneapple-constitutive-j2-oracle
description: Compare history-dependent material behavior to a J2 reference oracle.
license: Apache-2.0
---

# pinneapple-constitutive-j2-oracle

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect J2Material assumptions and radial-return update.
2. Use strain histories compatible with small-strain isotropic/kinematic hardening.
3. Compare stress, internal state and dissipation and reject unsupported finite-strain claims.

Inspect the actual source definitions for `J2Material` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Reference discrepancy and thermodynamic check evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_veriphysics/constitutive_reference.py` — primary implementation to inspect.
- `src/pinneapple_veriphysics/constitutive.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
