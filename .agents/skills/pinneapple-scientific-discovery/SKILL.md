---
name: pinneapple-scientific-discovery
description: Fit candidate governing equations with SINDy/PDE-FIND and test dimensional consistency and held-out generalization.
license: Apache-2.0
---

# pinneapple-scientific-discovery

**Route** — any production or client use needs `pinneapple-veriphysics` and the *benchmarks* skills first.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.discover with physically justified candidate terms, measured derivatives and explicit dimensions.
2. Split independent trajectories/fields before identification; compare sparsity/fit and held-out residual, verify every term can add to the target.
3. Report non-identifiability and noise sensitivity; never present a fitted law as established physics without evidence.

## Deliver

Candidate equations/coefficients/units, held-out results, dimensional checks and competing hypotheses. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/44-scientific-discovery.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/discovery.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
