---
name: pinneapple-rom-meshless-study
description: Compare reduced-order models and meshless solvers on held-out snapshots or known PDE references.
license: Apache-2.0
---

# pinneapple-rom-meshless-study

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect load_snapshots, rom_study/ReducedModel and meshless_study contracts.
2. Separate training/test snapshots by run, measure reduction rank/energy and field error, compare runtime to baseline with same fidelity; use known solution for meshless discretization and convergence.
3. Do not report reconstruction as future forecasting.

## Deliver

Rank/runtime/error table, held-out or numerical reference, method scope and failure modes. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/rom_and_meshless_studies.md` — primary workflow and evidence.
- `src/pinneapple_neural/architectures/rom/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
