---
name: pinneapple-digital-oilfield
description: Use the illustrative digital oil field workflow for production trajectories and ESP anomaly checks.
license: Apache-2.0
---

# pinneapple-digital-oilfield

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect demo_field/run_timeline/assess_esp and model assumptions; keep analytical/synthetic data distinct from field measurements and reservoir simulation.
2. Verify unit/range, time trajectory and injected anomaly labels; compare actual data only when supplied and do not infer operational decisions.

## Deliver

Illustrative scenario outputs, source tags, anomaly evidence and missing field validation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/digital_oil_field.md` — primary workflow and evidence.
- `examples/digital_oil_field_pinneapple.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
