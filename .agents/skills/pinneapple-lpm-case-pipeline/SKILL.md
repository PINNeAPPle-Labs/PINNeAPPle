---
name: pinneapple-lpm-case-pipeline
description: Build geometry/mesh/DOE/solver case pipelines for native Large Physics Model campaigns.
license: Apache-2.0
---

# pinneapple-lpm-case-pipeline

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect lpm_case cad/case/meshing/quality/doe/runner contracts; declare surface tags, materials, boundary conditions, parameters and solver prerequisites.
2. Check geometry/mesh quality and case identity, cache and timeout, record extracted arrays and row status.
3. Reject missing solver or invalid cases; do not imply a trained general foundation model.

## Deliver

Case schema/digests, solver files and statuses, dataset record, missing requirements. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/lpm_case_pipeline.md` — primary workflow and evidence.
- `src/pinneapple_neural/lpm_case/case.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
