---
name: pinneapple-program-audit
description: Audit PINNeAPPle implementation status, phase acceptance evidence, and blockers before roadmap or release decisions.
license: Apache-2.0
---

# pinneapple-program-audit

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
