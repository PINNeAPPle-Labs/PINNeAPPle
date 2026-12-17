---
name: pinneapple-lpm-design-space-training
description: Train one geometry-conditioned Large Physics Model across a supported design space.
license: Apache-2.0
---

# pinneapple-lpm-design-space-training

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect run and families and choose the actual supported family and reference.
2. Generate a dataset with geometry-disjoint splits and verified geometry and field units.
3. Fit with an explicit budget and inspect the model card, held-out relative L2 and OOD probes.
4. Report reference fidelity rather than real-part certification.

## Deliver

Design-space dataset manifest, checkpoint, model card and observed held-out/OOD evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/lpm_pipeline.md` — primary workflow and evidence.
- `src/pinneapple_neural/lpm_pipeline.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
