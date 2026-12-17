---
name: pinneapple-evidence-bound-report
description: Generate engineering reports whose claims are constrained by measured evidence and available writers.
license: Apache-2.0
---

# pinneapple-evidence-bound-report

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.report.formats and evidence-bound Claim/Evidence/Narrative contracts.
2. Bind every quantitative claim to a recorded metric, unit, scope and actual decision; render only supported format and reopen it.
3. Do not fabricate experiment values or omit failed required checks.

## Deliver

Report and evidence index, available format, actual run references and report integrity checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/30-automated-report-engine.md` — primary workflow and evidence.
- `src/pinneapple/report.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
