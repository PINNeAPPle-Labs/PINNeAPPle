---
name: pinneapple-dataset-physics-audit
description: Audit whether a dataset satisfies its claimed PDE and physical regime.
license: Apache-2.0
---

# pinneapple-dataset-physics-audit

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect documented physics checks.
2. Verify field coordinates, units and PDE assumptions.
3. Evaluate residuals and regime-stratified findings separately from train/test hygiene.

## Deliver

Dataset physics audit findings and unverified regimes. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/dataset_audit.md` — primary workflow and evidence.
- `src/pinneapple_data/audit.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
