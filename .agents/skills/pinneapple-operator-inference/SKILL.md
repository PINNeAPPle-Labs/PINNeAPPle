---
name: pinneapple-operator-inference
description: Fit a reduced operator-inference time stepper and verify conservation and fine-scale fidelity.
license: Apache-2.0
---

# pinneapple-operator-inference

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect POD/OpInf example and discrete periodic advection-diffusion reference; vary rank with training snapshots only.
2. Evaluate unseen initial conditions over held-out horizon for tracer mass, high-frequency energy and divergence.
3. Avoid choosing rank solely by snapshot energy; preserve reference scale.

## Deliver

Basis/rank and step contract, reference trajectory and invariant/spectral checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/06_opinf_weather_advection.py` — primary workflow and evidence.
- `docs/guides/spectral_fidelity.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
