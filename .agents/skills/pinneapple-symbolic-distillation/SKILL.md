---
name: pinneapple-symbolic-distillation
description: Distill a learned model into a symbolic approximation.
license: Apache-2.0
---

# pinneapple-symbolic-distillation

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Specify variables, units and target domain.
2. Inspect documented symbolic regression workflow.
3. Compare expression to source model and independent reference outside fit points.

## Deliver

Symbolic expression and measured approximation error. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/symbolic_distillation.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/symbolic_distillation.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
