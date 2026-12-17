---
name: pinneapple-engineering-reasoning
description: Trace engineering requirements to computed failure modes, countermeasures and checked design decisions.
license: Apache-2.0
---

# pinneapple-engineering-reasoning

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pinneapple_reason reason/library/cases and actual calculation for each requirement.
2. Start from a baseline, quantify failure mechanism with units, compare countermeasure and cost, rerun all affected requirements.
3. Mark unsupported failure modes, avoid narrative that asserts success without calculation.

## Deliver

Requirement-to-evidence chain, candidate comparisons, failed/unknown checks and rationale. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/chain_of_whys.md` — primary workflow and evidence.
- `src/pinneapple_reason/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
