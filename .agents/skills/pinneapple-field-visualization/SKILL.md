---
name: pinneapple-field-visualization
description: Render scalar/vector/tensor fields and trajectories and verify exported data-backed visualization artifacts.
license: Apache-2.0
---

# pinneapple-field-visualization

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 28's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use pp.visualize.render_field and verify with explicit axes, units, locations and array kind.
2. Preserve numeric field, coordinates and time; reopen VTU and picture/animation and check data, nonblank image and frame count.
3. Use a consistent color scale when comparing and do not turn qualitative images into field evidence.

## Deliver

Checked output paths, field/array metadata, scale, render checks and underlying solver/model verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/28-unified-visualization-api.md` — primary workflow and evidence.
- `src/pinneapple_tools/visualization/fields.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
