---
name: pinneapple-dynamics-early-warning
description: Evaluate early-warning indicators for regime changes.
license: Apache-2.0
---

# pinneapple-dynamics-early-warning

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Define event labels and lead-time window.
2. Compute indicators only from available history.
3. Validate false alarm rate and lead times across held-out trajectories.

## Deliver

Early-warning performance with uncertainty. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/dynamics_early_warning.md` — primary workflow and evidence.
- `src/pinneapple_analysis/dynamics/early_warning.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
