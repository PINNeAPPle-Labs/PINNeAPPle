---
name: pinneapple-autonomous-physics-lab
description: Plan a scientific loop over a costly reference simulator with a fixed mission, evidence and experiment budget.
license: Apache-2.0
---

# pinneapple-autonomous-physics-lab

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect AutonomousLab Mission/Budget/Limit and FunctionSimulator; define objectives, validation and costs.
2. Review the baseline and authorized budget, evaluate designs, compare models and select the next experiment only using available evidence.
3. Record rejected proposals, reference calls and refund no fictitious budget.

## Deliver

Mission and experiment ledger, candidate checks, validated domain and next action or refusal. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/autonomous_lab.md` — primary workflow and evidence.
- `src/pinneapple_autolab/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
