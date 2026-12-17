---
name: pinneapple-sensor-assimilation
description: Align sensor streams and validate state estimation/filter updates against independent reference trajectories.
license: Apache-2.0
---

# pinneapple-sensor-assimilation

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 26's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use pp.dt Grid/align for observed, filled and gap labeling; preserve timestamps and quality flags, never fill gaps with zeros.
2. Select state/measurement/noise models and check filter against the exact linear-Gaussian reference where applicable.
3. Audit covariance, innovations, missing readings and drift against held-out time.

## Deliver

Aligned telemetry provenance, estimator/config, reference disagreement, drift and missing-data status. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/26-data-assimilation-and-sensor-integration.md` — primary workflow and evidence.
- `src/pinneapple_analysis/state_estimation/reference.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
