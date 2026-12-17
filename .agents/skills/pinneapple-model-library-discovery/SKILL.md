---
name: pinneapple-model-library-discovery
description: Select a released model from the library by evidence tier.
license: Apache-2.0
---

# pinneapple-model-library-discovery

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect verified and experimental tiers and design-space model limits.
2. Confirm weights, license, reference scope and preprocessing.
3. Test minimal inference without upgrading experimental status.

## Deliver

Model selection and compatibility notes. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/model_library.md` — primary workflow and evidence.
- `docs/guides/model_zoo.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
