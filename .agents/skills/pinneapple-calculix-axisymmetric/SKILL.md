---
name: pinneapple-calculix-axisymmetric
description: Generate and check CalculiX axisymmetric radial/axial meshes and CAX4/CAX8 structural decks.
license: Apache-2.0
---

# pinneapple-calculix-axisymmetric

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect deck.geometry_2d/QuadGrid; verify r-z coordinate convention, axis conditions, force/pressure convention and valid element type.
2. Use the Lamé cylinder reference; inspect stress/displacement errors and convergence on refined mesh, logs and solver availability.
3. Do not substitute degenerate 3D bricks.

## Deliver

Mesh/deck, stress/displacement reference comparison, force convention, convergence and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/calculix_axisymmetric.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/calculix/contact/deck.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
