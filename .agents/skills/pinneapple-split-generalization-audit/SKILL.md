---
name: pinneapple-split-generalization-audit
description: Audit group, temporal, parameter-band and fidelity splits for leakage and out-of-domain evidence.
license: Apache-2.0
---

# pinneapple-split-generalization-audit

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 17's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use leakage split/audit_all and SplitArtifact/operating_domain; choose group IDs reflecting geometry, run or trajectory.
2. Quantify overlap and the distance of held-out features from train ranges, fit normalizers only on training data.
3. Verify calibration/test separation.
4. Label interpolation and extrapolation separately.

## Deliver

Split IDs, leak audit, range distances, training-only transform evidence and generalization scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/17-data-splitting-and-generalization.md` — primary workflow and evidence.
- `src/pinneapple_data/leakage.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
