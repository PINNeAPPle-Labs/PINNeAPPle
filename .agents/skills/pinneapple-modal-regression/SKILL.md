---
name: pinneapple-modal-regression
description: Train tabular structural natural-frequency models with dimensional and metamorphic physics checks.
license: Apache-2.0
---

# pinneapple-modal-regression

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the cantilever-frequency example, material/geometry bounds and Euler-Bernoulli reference assumptions.
2. Compare log-law regression and MLP under same inputs and split, test stiffness/density scaling and independent frequency errors; guard regime/geometry range.

## Deliver

Frequency model/units, reference and metamorphic relations, held-out errors and range. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/12_regression_cantilever_modal.py` — primary workflow and evidence.
- `docs/guides/dimensional_check.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
