---
name: pinneapple-physics-diffusion
description: Generate physics-aware Darcy field samples and check physical realism, diversity and memorization.
license: Apache-2.0
---

# pinneapple-physics-diffusion

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect PhysicsInformedDiffusion example and permeability/pressure representation.
2. Compare solving generated input fields with joint generated input/output, check PDE residual/flux on each field, sample distribution diversity and nearest training samples.
3. Hold out independent data and do not call visually plausible samples simulations.

## Deliver

Generator and data source, per-sample audit, diversity/memorization and failure verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/10_diffusion_darcy_generative.py` — primary workflow and evidence.
- `docs/guides/dataset_audit.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
