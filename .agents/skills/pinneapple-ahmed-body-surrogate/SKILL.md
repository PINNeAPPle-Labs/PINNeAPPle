---
name: pinneapple-ahmed-body-surrogate
description: Run an Ahmed-body external-flow surrogate study from slant-angle geometry to checked CFD, drag and pressure predictions.
license: Apache-2.0
---

# pinneapple-ahmed-body-surrogate

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use the documented Ahmed body stages; check geometry/slant units, mesh, solver and wind-tunnel reference.
2. Compare drag and field/scalar consistency on unseen angles, acknowledge steady-RANS peak limitations, and keep CFD vs experimental evidence distinct.

## Deliver

Case and split IDs, field and drag errors, reference fidelity, CFD convergence and query gate. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/ahmed_body_end_to_end.md` — primary workflow and evidence.
- `src/pinneapple_flow/flows/ahmed_body_end_to_end.json` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
