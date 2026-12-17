---
name: pinneapple-fluidsbench-scoring
description: Map native CFD-surrogate outputs to official FluidsBench scoring support and build validated result packages.
license: Apache-2.0
---

# pinneapple-fluidsbench-scoring

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect Checkout and dataset/support release/digests; preserve official split IDs, entity identities, mapping method and coverage.
2. Use official reductions/composite rather than local approximations; validate the package with the current official toolchain; distinguish eligible submission from actual submission.

## Deliver

Dataset/support digest, mapped coverage, official metrics, validator output and submission assessment. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/fluidsbench.md` — primary workflow and evidence.
- `src/pinneapple_arena/fluidsbench/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
