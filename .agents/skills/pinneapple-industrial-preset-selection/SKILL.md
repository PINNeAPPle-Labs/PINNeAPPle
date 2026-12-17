---
name: pinneapple-industrial-preset-selection
description: Select a supported industrial workflow preset.
license: Apache-2.0
---

# pinneapple-industrial-preset-selection

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Match asset and physics scope with documented presets.
2. Inspect required geometry, solver settings and data.
3. Fill missing assumptions explicitly before launching.

## Deliver

Preset choice and adaptation checklist. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/industrial_presets.md` — primary workflow and evidence.
- `docs/guides/design_studies.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
