---
name: pinneapple-program-audit
description: Audit PINNeAPPle implementation status, phase acceptance evidence, and blockers before roadmap or release decisions.
license: Apache-2.0
---

# pinneapple-program-audit

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 01's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Read the phase status file, dependency graph and acceptance criteria.
2. Run the documented status check before summarizing; inspect cited evidence and mark any unverified criterion or unavailable backend.
3. Distinguish code present from exercised and approved.
4. Do not update status from guessed file counts.

## Deliver

A phase-by-phase evidence table, blockers, exact ref, status-check output, and next verification steps. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/01-infrastructure-audit.md` — primary workflow and evidence.
- `scripts/program_status.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
