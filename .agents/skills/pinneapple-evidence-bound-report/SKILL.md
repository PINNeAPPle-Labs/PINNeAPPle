---
name: pinneapple-evidence-bound-report
description: Generate engineering reports whose claims are constrained by measured evidence and available writers.
license: Apache-2.0
---

# pinneapple-evidence-bound-report

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 30's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Inspect pp.report.formats and evidence-bound Claim/Evidence/Narrative contracts.
2. Bind every quantitative claim to a recorded metric, unit, scope and actual decision; render only supported format and reopen it.
3. Do not fabricate experiment values or omit failed required checks.

## Deliver

Report and evidence index, available format, actual run references and report integrity checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/30-automated-report-engine.md` — primary workflow and evidence.
- `src/pinneapple/report.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
