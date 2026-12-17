---
name: pinneapple-openfoam-numerical-preflight
description: Inspect known OpenFOAM connector numerical limits before running a campaign.
license: Apache-2.0
---

# pinneapple-openfoam-numerical-preflight

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use preflight limits_for/decision/unsupported and confirm OpenFOAM version and target case.
2. Review evidence for buoyant/free-surface and closure restrictions, verify exact applicable conditions and mitigations.
3. Run a bounded reference check if authorized; do not project one version's result to another or bypass a refusal.

## Deliver

Version-specific limit report, applicable restriction, measured evidence and safe alternatives. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/openfoam_numerical_limits.md` — primary workflow and evidence.
- `src/pinneapple_data/preflight/limits.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
