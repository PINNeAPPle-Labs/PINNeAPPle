---
name: pinneapple-geometry-token-operator
description: Build and compare raw point-cloud geometry token operators for spatial field queries.
license: Apache-2.0
---

# pinneapple-geometry-token-operator

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect GeometryTokenOperator and registered geotokens variants; verify context point features, query coordinates/masks and target shape.
2. Use whole-geometry splits, compare to point and mesh baselines on same support and test query-set consistency; report tuning budget and avoid claiming proprietary implementation equivalence.

## Deliver

Model/data contract, held-out field errors, query tests, cost and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geotokens.md` — primary workflow and evidence.
- `src/pinneapple_neural/architectures/neural_operators/geotokens.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
