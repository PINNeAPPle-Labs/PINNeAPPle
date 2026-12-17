---
name: pinneapple-lpm-case-pipeline
description: Build geometry/mesh/DOE/solver case pipelines for native Large Physics Model campaigns.
license: Apache-2.0
---

# pinneapple-lpm-case-pipeline

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect lpm_case cad/case/meshing/quality/doe/runner contracts; declare surface tags, materials, boundary conditions, parameters and solver prerequisites.
2. Check geometry/mesh quality and case identity, cache and timeout, record extracted arrays and row status.
3. Reject missing solver or invalid cases; do not imply a trained general foundation model.

## Deliver

Case schema/digests, solver files and statuses, dataset record, missing requirements. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/lpm_case_pipeline.md` — primary workflow and evidence.
- `src/pinneapple_neural/lpm_case/case.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
