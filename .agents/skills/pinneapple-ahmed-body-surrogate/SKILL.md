---
name: pinneapple-ahmed-body-surrogate
description: Run an Ahmed-body external-flow surrogate study from slant-angle geometry to checked CFD, drag and pressure predictions.
license: Apache-2.0
---

# pinneapple-ahmed-body-surrogate

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use the documented Ahmed body stages; check geometry/slant units, mesh, solver and wind-tunnel reference.
2. Compare drag and field/scalar consistency on unseen angles, acknowledge steady-RANS peak limitations, and keep CFD vs experimental evidence distinct.

## Deliver

Case and split IDs, field and drag errors, reference fidelity, CFD convergence and query gate. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/ahmed_body_end_to_end.md` — primary workflow and evidence.
- `src/pinneapple_flow/flows/ahmed_body_end_to_end.json` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
