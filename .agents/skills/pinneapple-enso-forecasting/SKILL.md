---
name: pinneapple-enso-forecasting
description: Compare physical, neural and hybrid ENSO/SST forecasts on fixed lead-time and temporal holdouts.
license: Apache-2.0
---

# pinneapple-enso-forecasting

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect enso dataset/forecasters/study and dataset provenance, region, climatology/anomaly definitions and horizon.
2. Reserve chronological test periods; compare persistence and conceptual/learned models on same lead times with anomaly metrics and uncertainty, flag regime shifts and missing data.
3. Never imply policy-grade forecast validation from a tutorial.

## Deliver

Temporal protocol, lead-wise baseline metrics, calibration and historical-data limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/enso_forecasting.md` — primary workflow and evidence.
- `src/pinneapple_systems/time_series/enso/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
