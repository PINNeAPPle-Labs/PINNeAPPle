---
name: pinneapple-hybrid-deeponet
description: Compare hybrid DeepONet branch/trunk architecture options and real-data transfer calibration.
license: Apache-2.0
---

# pinneapple-hybrid-deeponet

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect SurrogateData/hybrid_search/fine_tune_real and branch/trunk contracts for MLP, RBF-KAN and Fourier choices.
2. Separate simulations, calibration measurements and independent tests; compare equal budgets and target field errors; report fine-tune performance and uncertainty without calling RBF-KAN original spline KAN.

## Deliver

Branch/trunk architecture and split, benchmark/transfer comparison, measured/calibration limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/hybrid_deeponet_real_data.md` — primary workflow and evidence.
- `src/pinneapple_analysis/surrogate/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
