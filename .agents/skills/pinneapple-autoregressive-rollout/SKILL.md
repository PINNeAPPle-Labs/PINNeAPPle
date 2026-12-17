---
name: pinneapple-autoregressive-rollout
description: Verify long-horizon surrogate rollout stability and define measured trustworthy horizon.
license: Apache-2.0
---

# pinneapple-autoregressive-rollout

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use rollout/validate_rollout with known initial states, dt, conserved quantities and independent reference trajectory; evaluate drift, finite values, spectral/statistical behavior and errors versus horizon.
2. Distinguish chaotic divergence from distribution agreement, flag beyond earliest failing horizon.

## Deliver

Horizon-resolved error and conservation, trust horizon and blocked extrapolation. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/rollout_validation.md` — primary workflow and evidence.
- `src/pinneapple_analysis/validation/rollout.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
