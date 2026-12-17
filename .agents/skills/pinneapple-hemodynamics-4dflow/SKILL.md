---
name: pinneapple-hemodynamics-4dflow
description: Analyze 4D flow datasets for research.
license: Apache-2.0
---

# pinneapple-hemodynamics-4dflow

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Verify coordinates, time, velocity units and segmentation.
2. Apply documented computational flow analysis.
3. Compare mass-balance and measured velocities without making clinical assessments.

## Deliver

Research flow metrics and data limitations. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/hemodynamics_4dflow.md` — primary workflow and evidence.
- `src/pinneapple_physics/hemodynamics.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
