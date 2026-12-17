---
name: pinneapple-koopman-latent-dynamics
description: Train Koopman autoencoders for nonlinear trajectories and validate latent multi-step dynamics.
license: Apache-2.0
---

# pinneapple-koopman-latent-dynamics

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect KoopmanAutoencoder/LinearisedPrediction and state scales.
2. Split independent initial conditions before fitting, compare reconstruction and rollout loss to baseline; inspect eigenvalues and actual physical invariant drift, decode trajectory and quantify trust horizon.
3. Do not assume linear latent dynamics guarantee physical stability.

## Deliver

Latent dimensions/eigenvalues, reconstruction and held-out rollout, trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/29_koopman_autoencoder.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
