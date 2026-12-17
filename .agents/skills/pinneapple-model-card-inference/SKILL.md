---
name: pinneapple-model-card-inference
description: Load versioned model registry artifacts and inspect digest, model cards, schema and query applicability.
license: Apache-2.0
---

# pinneapple-model-card-inference

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.zoo list/info/load and model_card, check SHA-256 and card sections, safe rebuild path and schema/preprocessing.
2. Test the documented reference case and actual query against the valid range; compare outputs to reference and run zoo validation before decision use.

## Deliver

Model provenance, weight/card version and digest status, reference comparison, input schema and query verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/31-model-registry-and-inference-api.md` — primary workflow and evidence.
- `src/pinneapple_core/model_card.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
