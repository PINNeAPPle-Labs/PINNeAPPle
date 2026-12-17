---
name: pinneapple-evidence-ledger
description: Seal check results and input identities in an auditable VeriPhysics evidence ledger.
license: Apache-2.0
---

# pinneapple-evidence-ledger

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use EvidenceLedger, exact hashes, timestamps and outputs; record each executed check independently with native status.
2. Distinguish missing record from pass and verify seal/digests before packaging.
3. Keep input reference/model version and scope, and do not fabricate missing runs.

## Deliver

Ledger record IDs, input hashes and measured statuses, missing/tampered evidence and decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/evidence_ledger.md` — primary workflow and evidence.
- `src/pinneapple_veriphysics/ledger.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
