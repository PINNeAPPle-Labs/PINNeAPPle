---
name: pinneapple-problem-specification
description: Create well-posed and dimensionally consistent physical problem specifications and verify PDE/BC/IC consistency.
license: Apache-2.0
---

# pinneapple-problem-specification

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Map coordinates, fields, material properties, governing terms and conditions into the existing pp.problem/ProblemSpec APIs.
2. Run consistency and identifiability checks before solve, resolve named geometry tags and missing conditions.
3. If a field is underdetermined or contradictory, refuse training until the specification is fixed.

## Deliver

Validated specification or explicit inconsistency/underdetermination evidence and required information. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/05-unified-problem-specification.md` — primary workflow and evidence.
- `src/pinneapple/problem.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
