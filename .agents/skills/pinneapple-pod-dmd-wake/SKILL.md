---
name: pinneapple-pod-dmd-wake
description: Fit POD/DMD reduced flow models on cylinder wake snapshots and check modal stability.
license: Apache-2.0
---

# pinneapple-pod-dmd-wake

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use the validated example's wake setup; record solver fidelity, Reynolds number and snapshot interval.
2. Fit POD/DMD on a settled training window only, score independent forecast, inspect eigenvalue modulus and fluctuation energy; compare transient-window failure to stable baseline.
3. Do not infer stability from low reconstruction error.

## Deliver

POD rank, DMD spectrum, rollout and energy checks, trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/05_pod_dmd_cylinder_wake.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
