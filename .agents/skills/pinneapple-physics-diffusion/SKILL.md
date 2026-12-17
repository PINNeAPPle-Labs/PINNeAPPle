---
name: pinneapple-physics-diffusion
description: Generate physics-aware Darcy field samples and check physical realism, diversity and memorization.
license: Apache-2.0
---

# pinneapple-physics-diffusion

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect PhysicsInformedDiffusion example and permeability/pressure representation.
2. Compare solving generated input fields with joint generated input/output, check PDE residual/flux on each field, sample distribution diversity and nearest training samples.
3. Hold out independent data and do not call visually plausible samples simulations.

## Deliver

Generator and data source, per-sample audit, diversity/memorization and failure verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/10_diffusion_darcy_generative.py` — primary workflow and evidence.
- `docs/guides/dataset_audit.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
