---
name: pinneapple-geotokens-result-reproduction
description: Reproduce reported geometry-token benchmark results.
license: Apache-2.0
---

# pinneapple-geotokens-result-reproduction

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Read reported task definitions and exact metrics.
2. Locate the available configuration and data.
3. Reproduce a small run and distinguish observed from published numbers.

## Deliver

Reproduction table and differences. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geotokens_results.md` — primary workflow and evidence.
- `docs/guides/geometry_surrogate_families.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
