---
name: pinneapple-cad-drawing-check
description: Read, generate and independently check CAD geometry, DXF drawings and STEP solids.
license: Apache-2.0
---

# pinneapple-cad-drawing-check

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 03's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use the drawing-check APIs and pp.geometry rather than assuming file export succeeded.
2. Declare drawing units/dimensions, topology, tolerance, expected solid volume and boundary tags; inspect dependencies (ezdxf/cadquery).
3. Reopen actual output with the independent parser and compare measured dimensions/volume.
4. Stop on a missing parser, invalid solid or inconsistent units.

## Deliver

CAD/drawing inventory, actual dimensions and tolerances, geometric checks and export verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/03-unified-geometry-api-cad.md` — primary workflow and evidence.
- `src/pinneapple_design/drawing_checks.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
