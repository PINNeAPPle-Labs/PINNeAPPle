---
name: pinneapple-meta-learning-pde
description: Evaluate meta-learning initialization and few-shot adaptation across PDE parameter families.
license: Apache-2.0
---

# pinneapple-meta-learning-pde

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect PDETaskSampler/ReptileTrainer and task-family contract, define source task distribution and disjoint target parameter tasks.
2. Compare meta-init vs random initialization at identical adaptation samples/epochs, held-out reference and PDE conditions.
3. Record failures outside task coverage and do not assume approximate template truth is exact.

## Deliver

Task split, adaptation curves and physics checks, transfer limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/12_meta_learning.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
