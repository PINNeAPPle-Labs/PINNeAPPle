---
name: pinneapple-geometry-library
description: Discover and regenerate documented geometry-library parts and choose appropriate detail level.
license: Apache-2.0
---

# pinneapple-geometry-library

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.geometries.list/info/build and inspect source dimensions, frame, units, geometry family and license.
2. Choose light/fine detail based on intended study and actual resource/download availability; verify watertightness, outward orientation and volume.
3. Do not treat visual geometry as validated simulation mesh.

## Deliver

Geometry ID, source parameters and frame, digest, quality and readiness. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geometry_library.md` — primary workflow and evidence.
- `src/pinneapple_design/geometry_library/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
