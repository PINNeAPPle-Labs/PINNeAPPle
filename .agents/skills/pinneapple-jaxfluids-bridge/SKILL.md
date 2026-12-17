---
name: pinneapple-jaxfluids-bridge
description: Probe JAX-Fluids integration for differentiable compressible cases and verify gradients.
license: Apache-2.0
---

# pinneapple-jaxfluids-bridge

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the documented bridge, supported cases and external license boundary; use the separately installed solver without copying restricted code.
2. Verify backend availability, config, units, numerical convergence and reference quantities; compare autodiff gradient with finite differences when appropriate.
3. Report unsupported cases and do not claim generic differentiable CFD.

## Deliver

Bridge version, run configuration/logs, numerical and gradient tests, scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/jaxfluids.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/jaxfluids.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
