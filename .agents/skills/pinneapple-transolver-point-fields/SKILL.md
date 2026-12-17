---
name: pinneapple-transolver-point-fields
description: Train point-feature and geometry-aware Transolver field models with verified spatial and geometry inputs.
license: Apache-2.0
---

# pinneapple-transolver-point-fields

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect Transolver/GeoTransolver input contract and factory catalog rather than assume model slugs; check coordinates first, channels, mask/radius and mesh or surface locations.
2. Compare against pointwise and graph baselines on identical geometry holdouts; measure field error/spread, coverage and compute, verify physical units and request gates.

## Deliver

Point/geometry contract, fair model comparison, held-out and gate evidence. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/neural_operators.md` — primary workflow and evidence.
- `docs/guides/surrogate_factory.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
