---
name: pinneapple-split-generalization-audit
description: Audit group, temporal, parameter-band and fidelity splits for leakage and out-of-domain evidence.
license: Apache-2.0
---

# pinneapple-split-generalization-audit

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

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
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
