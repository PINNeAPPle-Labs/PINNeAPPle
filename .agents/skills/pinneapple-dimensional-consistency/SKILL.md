---
name: pinneapple-dimensional-consistency
description: Check equation terms, declared dimensions and units before physical model training or inference.
license: Apache-2.0
---

# pinneapple-dimensional-consistency

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.check_dimensions and declared coordinate/field/parameter units.
2. Reconcile derived units term by term including derivatives and coefficients; distinguish nondimensional symbols and scaling from physical-unit inputs.
3. Refuse ambiguous or incompatible terms and fix the specification, not the tolerance.

## Deliver

Dimensional audit with expression terms, expected and actual units, assumptions and correction plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/dimensional_check.md` — primary workflow and evidence.
- `src/pinneapple/equations.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
