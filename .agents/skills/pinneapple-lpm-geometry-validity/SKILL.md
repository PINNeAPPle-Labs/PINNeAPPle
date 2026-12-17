---
name: pinneapple-lpm-geometry-validity
description: Reject invalid generated geometry before LPM dataset creation.
license: Apache-2.0
---

# pinneapple-lpm-geometry-validity

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect check_cloud, check_surface and check_design.
2. Test coordinate scale, degenerate cells and surface consistency against declared geometry.
3. Use require to reject invalid designs before they become reference samples.

Inspect the actual source definitions for `GeometryRejected`, `check_cloud`, `check_surface`, `check_design`, `require` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Per-design quality diagnostics and rejected geometries. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_neural/lpm_stages/validity.py` — primary implementation to inspect.
- `src/pinneapple_neural/lpm_stages/dataset.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
