---
name: pinneapple-report
description: Turn a finished run into a report where every number has a file behind it, separating what was executed from what was planned. Use for a technical report, a client deliverable, a benchmark table or a status document.
license: Apache-2.0
---

# pinneapple-report

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. List the artefacts before writing a line: which files exist under `results/` or `lab/`, and which stage wrote each one. A number without a file is not a result.
2. Build the tables from those files with code, not from memory or from an earlier draft. A metric that is missing becomes a row that says "not measured", never an estimate.
3. Separate three states explicitly — executed (command and artefact), planned (prerequisite), blocked (reason) — and never let a plan read as a run.
4. Attach the physics qualification to the numbers it qualifies: trust card or the equivalent residual, boundary-condition and conservation checks, and say which ones failed, not only which passed.
5. Put the limitations where the reader meets the number — validated envelope, held-out machines or sites, the target that was missed — rather than in a closing paragraph.

## Deliver

One row per claim, each with its artefact path and the command that produced it, plus the list of what was not executed. The figures are generated from the same files as the tables, so the two cannot disagree.

## Repository references

- `docs/guides/model_cards.md` — what a model card states and what it may not claim.
- `docs/guides/signed_trust_report.md` — the signed report and its evidence fields.
- `docs/program/usage/README.md` — 44 worked use cases, each with a block that runs.
- `AGENTS.md` — what may never be reported without its checks.
