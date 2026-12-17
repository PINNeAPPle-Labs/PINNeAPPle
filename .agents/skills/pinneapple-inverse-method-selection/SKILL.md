---
name: pinneapple-inverse-method-selection
description: Choose an inverse estimator after testing structural and practical identifiability.
license: Apache-2.0
---

# pinneapple-inverse-method-selection

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 23's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use selection.select or solve_auto; review the identifiability rank, sensitivities, ambiguous parameter combinations and prior assumptions.
2. When unidentifiable, report the refusal and propose measurements/experiments to break degeneracy.
3. Compare selected estimator with reference/held-out measurements and calibrated intervals.

## Deliver

Estimator rationale, rank/sensitivity evidence, uncertainty, prior-dependent conclusions or refusal. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/23-automatic-inverse-method-selection.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/selection.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
