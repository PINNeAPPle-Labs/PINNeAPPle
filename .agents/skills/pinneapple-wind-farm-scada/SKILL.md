---
name: pinneapple-wind-farm-scada
description: Assess wind-power curves and analytical wake models against chronological public or provided SCADA data.
license: Apache-2.0
---

# pinneapple-wind-farm-scada

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect wind dataset provenance, timestamps, wind direction/speed and rated power, turbine and wake model assumptions.
2. Use chronological holdouts and compare binned IEC, physical-constrained and learned baselines; check power bounds/monotonic regimes, wake bias and coverage.
3. Report real data versus modeled wake and not fleet-wide validation.

## Deliver

Time split, curve/error and physics-check table, wake validation, known limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/wind_power.md` — primary workflow and evidence.
- `src/pinneapple_systems/wind/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
