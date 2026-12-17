---
name: pinneapple-calculix-axisymmetric
description: Generate and check CalculiX axisymmetric radial/axial meshes and CAX4/CAX8 structural decks.
license: Apache-2.0
---

# pinneapple-calculix-axisymmetric

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect deck.geometry_2d/QuadGrid; verify r-z coordinate convention, axis conditions, force/pressure convention and valid element type.
2. Use the Lamé cylinder reference; inspect stress/displacement errors and convergence on refined mesh, logs and solver availability.
3. Do not substitute degenerate 3D bricks.

## Deliver

Mesh/deck, stress/displacement reference comparison, force convention, convergence and limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/calculix_axisymmetric.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/calculix/contact/deck.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
