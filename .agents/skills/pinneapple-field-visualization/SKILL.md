---
name: pinneapple-field-visualization
description: Render scalar/vector/tensor fields and trajectories and verify exported data-backed visualization artifacts.
license: Apache-2.0
---

# pinneapple-field-visualization

**Route** — the run that produces the numbers: `pinneapple-surrogate` or `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.visualize.render_field and verify with explicit axes, units, locations and array kind.
2. Preserve numeric field, coordinates and time; reopen VTU and picture/animation and check data, nonblank image and frame count.
3. Use a consistent color scale when comparing and do not turn qualitative images into field evidence.

## Deliver

Checked output paths, field/array metadata, scale, render checks and underlying solver/model verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/28-unified-visualization-api.md` — primary workflow and evidence.
- `src/pinneapple_tools/visualization/fields.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
