---
name: pinneapple-hull-resistance
description: Plan verified hull resistance and field surrogate studies over ship geometries.
license: Apache-2.0
---

# pinneapple-hull-resistance

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect HullForm, ShipResistance and qa_checks, define draft/speed/water density, hull bounds and solver fidelity.
2. Verify geometry and reference CFD free-surface/force checks; hold out full hulls, compare pressure/wave/resistance and speed with same fidelity, assess out-of-range cases and rerun chosen design.

## Deliver

Hull IDs, reference cases and resistance/field errors, signed-scope evidence and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/hull_resistance_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/naval/ship_resistance.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
