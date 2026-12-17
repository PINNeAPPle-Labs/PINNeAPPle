---
name: pinneapple-hull-resistance
description: Plan verified hull resistance and field surrogate studies over ship geometries.
license: Apache-2.0
---

# pinneapple-hull-resistance

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect HullForm, ShipResistance and qa_checks, define draft/speed/water density, hull bounds and solver fidelity.
2. Verify geometry and reference CFD free-surface/force checks; hold out full hulls, compare pressure/wave/resistance and speed with same fidelity, assess out-of-range cases and rerun chosen design.

## Deliver

Hull IDs, reference cases and resistance/field errors, signed-scope evidence and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/hull_resistance_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/naval/ship_resistance.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
