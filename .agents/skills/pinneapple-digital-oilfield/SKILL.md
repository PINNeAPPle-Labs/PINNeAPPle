---
name: pinneapple-digital-oilfield
description: Use the illustrative digital oil field workflow for production trajectories and ESP anomaly checks.
license: Apache-2.0
---

# pinneapple-digital-oilfield

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect demo_field/run_timeline/assess_esp and model assumptions; keep analytical/synthetic data distinct from field measurements and reservoir simulation.
2. Verify unit/range, time trajectory and injected anomaly labels; compare actual data only when supplied and do not infer operational decisions.

## Deliver

Illustrative scenario outputs, source tags, anomaly evidence and missing field validation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/digital_oil_field.md` — primary workflow and evidence.
- `examples/digital_oil_field_pinneapple.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
