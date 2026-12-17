---
name: pinneapple-meta-learning-pde
description: Evaluate meta-learning initialization and few-shot adaptation across PDE parameter families.
license: Apache-2.0
---

# pinneapple-meta-learning-pde

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect PDETaskSampler/ReptileTrainer and task-family contract, define source task distribution and disjoint target parameter tasks.
2. Compare meta-init vs random initialization at identical adaptation samples/epochs, held-out reference and PDE conditions.
3. Record failures outside task coverage and do not assume approximate template truth is exact.

## Deliver

Task split, adaptation curves and physics checks, transfer limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/12_meta_learning.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
