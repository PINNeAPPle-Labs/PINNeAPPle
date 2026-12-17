---
name: pinneapple-pod-dmd-wake
description: Fit POD/DMD reduced flow models on cylinder wake snapshots and check modal stability.
license: Apache-2.0
---

# pinneapple-pod-dmd-wake

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use the validated example's wake setup; record solver fidelity, Reynolds number and snapshot interval.
2. Fit POD/DMD on a settled training window only, score independent forecast, inspect eigenvalue modulus and fluctuation energy; compare transient-window failure to stable baseline.
3. Do not infer stability from low reconstruction error.

## Deliver

POD rank, DMD spectrum, rollout and energy checks, trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/05_pod_dmd_cylinder_wake.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
