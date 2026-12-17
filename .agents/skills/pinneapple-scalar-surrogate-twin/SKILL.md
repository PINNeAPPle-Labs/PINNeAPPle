---
name: pinneapple-scalar-surrogate-twin
description: Verify scalar surrogate predictions and expose a restricted twin page.
license: Apache-2.0
---

# pinneapple-scalar-surrogate-twin

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect verify_against_model and surrogate_twin.
2. Evaluate independent scalar inputs within declared bounds.
3. Distinguish model evaluations from simulated or live sensor updates.

## Deliver

Point verification evidence and scalar view limits. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/verify_and_scalar_twin.md` — primary workflow and evidence.
- `src/pinneapple_autolab/study/verify.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
