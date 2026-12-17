---
name: pinneapple-koopman-latent-dynamics
description: Train Koopman autoencoders for nonlinear trajectories and validate latent multi-step dynamics.
license: Apache-2.0
---

# pinneapple-koopman-latent-dynamics

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect KoopmanAutoencoder/LinearisedPrediction and state scales.
2. Split independent initial conditions before fitting, compare reconstruction and rollout loss to baseline; inspect eigenvalues and actual physical invariant drift, decode trajectory and quantify trust horizon.
3. Do not assume linear latent dynamics guarantee physical stability.

## Deliver

Latent dimensions/eigenvalues, reconstruction and held-out rollout, trust horizon. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/29_koopman_autoencoder.py` — primary workflow and evidence.
- `docs/guides/rollout_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
