---
name: pinneapple-pipeline-architecture
description: Plan a modular engineering pipeline DAG without claiming execution.
license: Apache-2.0
---

# pinneapple-pipeline-architecture

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Map problem, steps and dependencies using documented Problem and plan.
2. Export JSON or Mermaid and list missing questions.
3. Treat planned solver/model candidates and gates as unverified.

## Deliver

Planning-only DAG and approval checkpoints. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/pipeline_architect.md` — primary workflow and evidence.
- `docs/guides/pipeline_advisor.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
