---
name: pinneapple-sensor-assimilation
description: Align sensor streams and validate state estimation/filter updates against independent reference trajectories.
license: Apache-2.0
---

# pinneapple-sensor-assimilation

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.dt Grid/align for observed, filled and gap labeling; preserve timestamps and quality flags, never fill gaps with zeros.
2. Select state/measurement/noise models and check filter against the exact linear-Gaussian reference where applicable.
3. Audit covariance, innovations, missing readings and drift against held-out time.

## Deliver

Aligned telemetry provenance, estimator/config, reference disagreement, drift and missing-data status. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/26-data-assimilation-and-sensor-integration.md` — primary workflow and evidence.
- `src/pinneapple_analysis/state_estimation/reference.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
