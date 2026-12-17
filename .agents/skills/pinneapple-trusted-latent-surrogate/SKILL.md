---
name: pinneapple-trusted-latent-surrogate
description: Validate a surrogate using latent geometry and trust evidence.
license: Apache-2.0
---

# pinneapple-trusted-latent-surrogate

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Verify latent representation and validity envelope.
2. Measure held-out field and reconstruction errors.
3. Apply physical checks and reject unsupported latent queries.

## Deliver

Surrogate card and latent-domain restrictions. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/trusted_latent_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_neural/architectures/rom/__init__.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
