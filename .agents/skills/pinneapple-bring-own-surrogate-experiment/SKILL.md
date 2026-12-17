---
name: pinneapple-bring-own-surrogate-experiment
description: Create a filed open surrogate experiment from your own simulations.
license: Apache-2.0
---

# pinneapple-bring-own-surrogate-experiment

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Prepare case geometry and field schema, including drawing interpretation where applicable.
2. Compare architectures using the documented table and identical split.
3. File measured results and mark unavailable data.

## Deliver

Dataset description, architecture table and recorded experiment. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/open_surrogate_experiments.md` — primary workflow and evidence.
- `src/pinneapple_arena/fieldbench/__init__.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
