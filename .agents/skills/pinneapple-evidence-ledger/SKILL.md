---
name: pinneapple-evidence-ledger
description: Seal check results and input identities in an auditable VeriPhysics evidence ledger.
license: Apache-2.0
---

# pinneapple-evidence-ledger

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use EvidenceLedger, exact hashes, timestamps and outputs; record each executed check independently with native status.
2. Distinguish missing record from pass and verify seal/digests before packaging.
3. Keep input reference/model version and scope, and do not fabricate missing runs.

## Deliver

Ledger record IDs, input hashes and measured statuses, missing/tampered evidence and decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/evidence_ledger.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/ledger.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
