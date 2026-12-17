---
name: pinneapple-validation-gallery
description: Reproduce selected validation-gallery cases.
license: Apache-2.0
---

# pinneapple-validation-gallery

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Match case physics and documented expected quantities.
2. Inspect inputs and references before running.
3. Compare observed metrics and label deviations.

## Deliver

Gallery reproduction evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/validation_gallery.md` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
