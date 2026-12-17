---
name: pinneapple-related-work-reproduction
description: Reproduce physics AI results from related work.
license: Apache-2.0
---

# pinneapple-related-work-reproduction

**Route** — any production or client use needs `pinneapple-veriphysics` and the *benchmarks* skills first.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Extract exact task, dataset, splits and metrics.
2. Locate documented reference implementation.
3. Rerun comparable settings with provenance and separate unsupported claims.

## Deliver

Reproduction evidence and discrepancy analysis. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/related_work_reproduction.md` — primary workflow and evidence.
- `docs/guides/reproducing_a_run.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
