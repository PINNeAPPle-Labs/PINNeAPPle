---
name: pinneapple-llm-pipeline-quality
description: Assess quality of an LLM-assisted engineering pipeline.
license: Apache-2.0
---

# pinneapple-llm-pipeline-quality

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect stages and accepted artifact schemas.
2. Test a known request with deliberate missing inputs.
3. Grade output groundedness, failure handling and evidence retention.

## Deliver

Quality evaluation and regression cases. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/pinneapple_llm_quality_pipeline.md` — primary workflow and evidence.
- `src/pinneapple_llm/qa/__init__.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
