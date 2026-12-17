---
name: pinneapple-cad-drawing-check
description: Read, generate and independently check CAD geometry, DXF drawings and STEP solids.
license: Apache-2.0
---

# pinneapple-cad-drawing-check

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
