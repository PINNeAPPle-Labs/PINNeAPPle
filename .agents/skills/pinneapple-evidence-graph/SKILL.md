---
name: pinneapple-evidence-graph
description: Construct a VeriPhysics evidence graph for engineering claims.
license: Apache-2.0
---

# pinneapple-evidence-graph

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect node and edge contracts.
2. Link claims to traceable artifacts and check outputs.
3. Detect missing dependencies or unsupported claims.

Inspect the actual source definitions for `IncompleteEvidence`, `ScopeReport`, `Evidence`, `register_verifier`, `verifier_for` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Evidence graph and unresolved claims. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_veriphysics/evidence_graph.py` — primary implementation to inspect.
- `src/pinneapple_veriphysics/README.md` — package entry point: what it exposes and in what order to read it.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
