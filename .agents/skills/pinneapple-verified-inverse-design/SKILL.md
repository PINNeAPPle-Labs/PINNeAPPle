---
name: pinneapple-verified-inverse-design
description: Generate constrained candidate designs with surrogates and verify higher-fidelity feasibility and manufacturability.
license: Apache-2.0
---

# pinneapple-verified-inverse-design

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 24's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use pp.design_opt DesignSpace/DesignProblem and a declared reference evaluator, constraints and manufacturing rules.
2. Select candidates from a bounded applicable envelope; evaluate them on the authoritative reference and reject any failed constraint.
3. Compare reference vs surrogate QoIs and cost; do not treat the surrogate Pareto front as the verified front.

## Deliver

Candidate and verified-front tables, constraint margins, reference provenance and refusal reasons. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/24-inverse-design-and-optimization.md` — primary workflow and evidence.
- `src/pinneapple_design/design_optimizer/study.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
