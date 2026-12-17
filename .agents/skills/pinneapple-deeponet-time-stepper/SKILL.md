---
name: pinneapple-deeponet-time-stepper
description: Compare DeepONet and FNO step operators on reaction-diffusion trajectories.
license: Apache-2.0
---

# pinneapple-deeponet-time-stepper

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect branch/trunk and increment vs next-state convention, dt and periodic boundaries.
2. Split independent Allen-Cahn trajectories, compare same evaluation points and time horizon.
3. Measure interface energy, high-frequency spurious spectrum, invariant drift and earliest trust horizon; refuse rollout beyond evidence.

## Deliver

Operator configs, trajectory split, L2/spectrum and rollout verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/03_deeponet_fno_reaction_diffusion.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
