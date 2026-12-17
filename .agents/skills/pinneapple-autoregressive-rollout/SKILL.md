---
name: pinneapple-autoregressive-rollout
description: Verify long-horizon surrogate rollout stability and define measured trustworthy horizon.
license: Apache-2.0
---

# pinneapple-autoregressive-rollout

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use rollout/validate_rollout with known initial states, dt, conserved quantities and independent reference trajectory; evaluate drift, finite values, spectral/statistical behavior and errors versus horizon.
2. Distinguish chaotic divergence from distribution agreement, flag beyond earliest failing horizon.

## Deliver

Horizon-resolved error and conservation, trust horizon and blocked extrapolation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/rollout_validation.md` — primary workflow and evidence.
- `src/pinneapple_analysis/validation/rollout.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
