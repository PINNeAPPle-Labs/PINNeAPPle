---
name: pinneapple-enso-forecasting
description: Compare physical, neural and hybrid ENSO/SST forecasts on fixed lead-time and temporal holdouts.
license: Apache-2.0
---

# pinneapple-enso-forecasting

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect enso dataset/forecasters/study and dataset provenance, region, climatology/anomaly definitions and horizon.
2. Reserve chronological test periods; compare persistence and conceptual/learned models on same lead times with anomaly metrics and uncertainty, flag regime shifts and missing data.
3. Never imply policy-grade forecast validation from a tutorial.

## Deliver

Temporal protocol, lead-wise baseline metrics, calibration and historical-data limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/enso_forecasting.md` — primary workflow and evidence.
- `src/pinneapple_systems/time_series/enso/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
