---
name: pinneapple-lpm-reference-equation-audit
description: Audit equations stated for LPM design-space families.
license: Apache-2.0
---

# pinneapple-lpm-reference-equation-audit

**Route** — any production or client use needs `pinneapple-veriphysics` and the *benchmarks* skills first.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Match declared LaTeX expressions to actual reference implementation and parameters.
2. Check dimensions and boundary assumptions.
3. Flag incomplete physics and no validation claim.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/lpm_equations.py` — primary implementation and contract.
- `docs/guides/lpm_pipeline.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions and evidence requirements.
