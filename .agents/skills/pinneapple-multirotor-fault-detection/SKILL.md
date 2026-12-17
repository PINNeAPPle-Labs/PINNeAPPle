---
name: pinneapple-multirotor-fault-detection
description: Simulate civilian multirotor dynamics and evaluate sensor/physical fault detection offline.
license: Apache-2.0
---

# pinneapple-multirotor-fault-detection

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect multirotor sim/faults/detect; define vehicle and sensor geometry, parameters, flight regime and simulated faults.
2. Calibrate thresholds on normal data, compare residual direction, detection delay and false-alarm behavior on independent trajectories.
3. Distinguish simulated anomaly from actual sensor evidence and never issue real control instructions.

## Deliver

Simulated fault catalog, ground truth, detector scores, limitations and commissioning gap. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/multirotor_flight.md` — primary workflow and evidence.
- `src/pinneapple_physics/multirotor/sim.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
