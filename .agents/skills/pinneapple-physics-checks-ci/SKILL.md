---
name: pinneapple-physics-checks-ci
description: Run physics regression tests alongside software CI.
license: Apache-2.0
---

# pinneapple-physics-checks-ci

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Choose inexpensive representative cases and physical invariants.
2. Set tolerances from reference evidence.
3. Make failures visible without relaxing checks to pass builds.

## Deliver

CI check list and physics regression outcomes. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/physics_checks_in_ci.md` — primary workflow and evidence.
- `docs/guides/check_power.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
