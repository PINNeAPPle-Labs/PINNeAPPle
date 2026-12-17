---
name: pinneapple-wind-farm-scada
description: Assess wind-power curves and analytical wake models against chronological public or provided SCADA data.
license: Apache-2.0
---

# pinneapple-wind-farm-scada

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect wind dataset provenance, timestamps, wind direction/speed and rated power, turbine and wake model assumptions.
2. Use chronological holdouts and compare binned IEC, physical-constrained and learned baselines; check power bounds/monotonic regimes, wake bias and coverage.
3. Report real data versus modeled wake and not fleet-wide validation.

## Deliver

Time split, curve/error and physics-check table, wake validation, known limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/wind_power.md` — primary workflow and evidence.
- `src/pinneapple_systems/wind/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
