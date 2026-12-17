---
name: pinneapple-digital-twin
description: Build and test an evidence-aware PINNeAPPle digital twin with state, sensor streams, surrogate or process models, observation updates, drift/anomaly monitoring, replay, and deployment boundaries. Use for dynamic engineering assets, live telemetry, state estimation and operational monitoring.
license: Apache-2.0
---

# pinneapple-digital-twin

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Specify the asset, intended decision, state/observed variables and units, input controls, sensor IDs/location, timestamp clock and update frequency, quality flags, expected latency, operating envelope, and failure behavior. A viewer or static prediction is not a live twin; a twin must update a state from observations and detect disagreement.
2. Choose the existing process model, reference solver or validated surrogate. Use the `pp.twin` facade or `pinneapple_systems.digital_twin` runtime after inspecting their current contracts. For a minimal smoke run, follow the walkthrough twin example or the quickstart with `MockStream`; label simulation, replay and synthetic readings explicitly. Never invent real telemetry.
3. Design an ingestion/replay step that handles units, time ordering, duplicates, missing or stale readings, sensor quality, geometry identity and provenance. Establish a chronological holdout and an independent calibration period. Connect a real broker or sensor only with authorization; never publish data, issue control commands or change equipment settings as part of a demo.
4. Inspect model update, observation/state estimation, prediction and simulation functions; check initialization and time alignment. Compare predicted fields and QoIs against held-out readings/references. Calibrate anomalies/drift thresholds on held-out data and evaluate false alerts/detection delay. Use the end-to-end twin workflow and rollout validation for supported cases; verify real vs synthetic origin and whether network/credentials are needed.
5. Check VeriPhysics/physics consistency, validated operating envelope, credible uncertainty, OOD and drift. Hold, flag or refuse untrusted updates and predictions instead of extrapolating into a control decision. Log evidence, model version, observation origin, stale status and reasons. Test failure and recovery, checkpoint/reload and replay before claiming deployment readiness.
6. For visualization, show the actual state and units, timestamps, reference and uncertainty, never a synthetic picture as live sensor evidence. For deployment inspect the walkthrough, verify boundary and access requirements, and keep control disabled unless a separately assessed and explicitly authorized integration exists.

## Deliver

A runnable bounded simulation/replay or clearly labeled plan, state and sensor contracts, provenance, validation and operating limits, anomaly/drift results, evidence artifacts and next commissioning steps. Do not call a mock stream live or claim a production-integrated twin without an observed integration and validation.

## Repository references

- `src/pinneapple/twin.py` — public twin facade.
- `src/pinneapple_systems/README.md` — runtime navigation.
- `docs/guides/digital_twin_end_to_end.md` — sensor origin, validation and drift.
- `examples/quickstart/10_digital_twin.py` — MockStream example.
- `examples/digital_twin_end_to_end/twin_on_real_sensors.py` — simulated and real-public-gauge workflows.
- `docs/program/walkthrough/code/08_digital_twin.py` — stateful API, persistence and domain example.
- `docs/program/walkthrough/README.md` — deployment and visualization steps.
- `docs/guides/rollout_validation.md` — rollout limits.
