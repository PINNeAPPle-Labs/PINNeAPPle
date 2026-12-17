---
name: pinneapple-ramp-campaign
description: Execute a simulation ramp campaign under checked conditions.
license: Apache-2.0
---

# pinneapple-ramp-campaign

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Specify ramp schedule, physical variables and admissible limits.
2. Stage small test cases and record solver convergence.
3. Detect failed or inconsistent runs before aggregation.

## Deliver

Campaign manifest and convergence evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/runner_ramp_campaign.md` — primary workflow and evidence.
- `src/pinneapple_simulation/pipelines/runner_ramp_campaign.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
