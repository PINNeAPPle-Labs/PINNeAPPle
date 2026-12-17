---
name: pinneapple-verified-inverse-design
description: Generate constrained candidate designs with surrogates and verify higher-fidelity feasibility and manufacturability.
license: Apache-2.0
---

# pinneapple-verified-inverse-design

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.design_opt DesignSpace/DesignProblem and a declared reference evaluator, constraints and manufacturing rules.
2. Select candidates from a bounded applicable envelope; evaluate them on the authoritative reference and reject any failed constraint.
3. Compare reference vs surrogate QoIs and cost; do not treat the surrogate Pareto front as the verified front.

## Deliver

Candidate and verified-front tables, constraint margins, reference provenance and refusal reasons. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/24-inverse-design-and-optimization.md` — primary workflow and evidence.
- `src/pinneapple_design/design_optimizer/study.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
