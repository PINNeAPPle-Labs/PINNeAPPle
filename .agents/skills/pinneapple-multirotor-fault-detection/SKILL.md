---
name: pinneapple-multirotor-fault-detection
description: Simulate civilian multirotor dynamics and evaluate sensor/physical fault detection offline.
license: Apache-2.0
---

# pinneapple-multirotor-fault-detection

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect multirotor sim/faults/detect; define vehicle and sensor geometry, parameters, flight regime and simulated faults.
2. Calibrate thresholds on normal data, compare residual direction, detection delay and false-alarm behavior on independent trajectories.
3. Distinguish simulated anomaly from actual sensor evidence and never issue real control instructions.

## Deliver

Simulated fault catalog, ground truth, detector scores, limitations and commissioning gap. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/multirotor_flight.md` — primary workflow and evidence.
- `src/pinneapple_physics/multirotor/sim.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
