---
name: pinneapple-lpm-design-space-refinement
description: Sample and refine geometry plus operating-condition ranges.
license: Apache-2.0
---

# pinneapple-lpm-design-space-refinement

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `unit`, `sample`, `Proposal`, `refine`, `as_specs` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Inspect sampling and refine proposal contract.
2. Declare physical bounds and geometry identities.
3. Compare coverage before additional reference runs, retaining holdout separation.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/lpm_stages/space.py` — primary implementation and contract.
- `docs/guides/lpm_pipeline.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions and evidence requirements.
