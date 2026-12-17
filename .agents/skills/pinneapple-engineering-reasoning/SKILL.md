---
name: pinneapple-engineering-reasoning
description: Trace engineering requirements to computed failure modes, countermeasures and checked design decisions.
license: Apache-2.0
---

# pinneapple-engineering-reasoning

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pinneapple_reason reason/library/cases and actual calculation for each requirement.
2. Start from a baseline, quantify failure mechanism with units, compare countermeasure and cost, rerun all affected requirements.
3. Mark unsupported failure modes, avoid narrative that asserts success without calculation.

## Deliver

Requirement-to-evidence chain, candidate comparisons, failed/unknown checks and rationale. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/chain_of_whys.md` — primary workflow and evidence.
- `src/pinneapple_reason/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
