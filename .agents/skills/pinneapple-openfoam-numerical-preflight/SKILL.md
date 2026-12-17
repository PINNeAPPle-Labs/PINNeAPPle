---
name: pinneapple-openfoam-numerical-preflight
description: Inspect known OpenFOAM connector numerical limits before running a campaign.
license: Apache-2.0
---

# pinneapple-openfoam-numerical-preflight

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use preflight limits_for/decision/unsupported and confirm OpenFOAM version and target case.
2. Review evidence for buoyant/free-surface and closure restrictions, verify exact applicable conditions and mitigations.
3. Run a bounded reference check if authorized; do not project one version's result to another or bypass a refusal.

## Deliver

Version-specific limit report, applicable restriction, measured evidence and safe alternatives. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/openfoam_numerical_limits.md` — primary workflow and evidence.
- `src/pinneapple_data/preflight/limits.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
