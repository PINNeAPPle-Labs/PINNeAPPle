---
name: pinneapple-zoo-finetuning
description: Evaluate fine-tuning a published zoo model against unchanged and from-scratch baselines.
license: Apache-2.0
---

# pinneapple-zoo-finetuning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pp.zoo.finetune_recipe, model card and suitable dataset split.
2. Use identical independent test split and data/compute budget, record fine-tuning fraction, seed, held-out metrics and uncertainty.
3. Use claim() only if its target is met; avoid leakage from pretrained models or selecting on test.

## Deliver

Three-way comparison, actual data budget and claim decision, reproducibility and validity limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/finetune_recipe.md` — primary workflow and evidence.
- `docs/guides/model_zoo.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
