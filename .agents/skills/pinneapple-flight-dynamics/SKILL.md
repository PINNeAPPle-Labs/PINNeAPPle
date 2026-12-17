---
name: pinneapple-flight-dynamics
description: Simulate civilian aircraft flight dynamics, trim, gust response and compare reference stability derivatives.
license: Apache-2.0
---

# pinneapple-flight-dynamics

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect flight catalog/trim/stability_derivatives and the VLM fidelity; specify geometry/mass/inertia, atmospheric conditions, control limits and flight regime.
2. Compare trim balance and stability derivatives against known references; use bounded simulated trajectories, report no RANS or real flight certification.

## Deliver

Trim/stability metrics, trajectory diagnostics, model fidelity and unverified conditions. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/flight_dynamics.md` — primary workflow and evidence.
- `src/pinneapple_simulation/flight/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
