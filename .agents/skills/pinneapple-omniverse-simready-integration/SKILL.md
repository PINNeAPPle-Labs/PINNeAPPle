---
name: pinneapple-omniverse-simready-integration
description: Assess the USD live-link integration and Cosmos plausibility checks.
license: Apache-2.0
---

# pinneapple-omniverse-simready-integration

**Route** — the run that produces the numbers: `pinneapple-surrogate` or `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect documented live-link output, stage/time samples and clip benchmark.
2. Verify units and transforms with a small asset.
3. Distinguish offline USD export, live integration and physical plausibility from appearance.

## Deliver

Compatibility report and verified asset handoff. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/omniverse_livelink_and_cosmos.md` — primary workflow and evidence.
- `src/pinneapple_tools/nvidia/__init__.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
