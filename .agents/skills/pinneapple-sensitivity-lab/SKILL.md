---
name: pinneapple-sensitivity-lab
description: Screen and freeze input parameters using the sensitivity lab.
license: Apache-2.0
---

# pinneapple-sensitivity-lab

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect supported model or simulation data and parameter distributions.
2. Choose Sobol/Morris/derivative measures and check correlations.
3. Validate any proposed frozen input by re-running the model and checking response variance.

## Deliver

Ranked sensitivities and methodological caveats. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/sensitivity_lab.md` — primary workflow and evidence.
- `docs/guides/uncertainty_and_sensitivity.md` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
