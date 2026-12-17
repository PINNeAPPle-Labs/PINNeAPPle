---
name: pinneapple-lpm-design-space-training
description: Train one geometry-conditioned Large Physics Model across a supported design space.
license: Apache-2.0
---

# pinneapple-lpm-design-space-training

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect run and families and choose the actual supported family and reference.
2. Generate a dataset with geometry-disjoint splits and verified geometry and field units.
3. Fit with an explicit budget and inspect the model card, held-out relative L2 and OOD probes.
4. Report reference fidelity rather than real-part certification.

## Deliver

Design-space dataset manifest, checkpoint, model card and observed held-out/OOD evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/lpm_pipeline.md` — primary workflow and evidence.
- `src/pinneapple_neural/lpm_pipeline.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
