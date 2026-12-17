---
name: pinneapple-reproduce
description: Reproduce a published or previously claimed result and state the gap honestly. Use for a paper reproduction, a leaderboard entry, a regression against an earlier campaign, or when a number from a document has to be re-earned.
license: Apache-2.0
---

# pinneapple-reproduce

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Pin the environment and the data before running: library version and commit, dataset version with its checksum, and the hardware when it can change the answer.
2. Take the protocol from the source rather than from an interpretation of it: split definition, target quantity, metric, tolerance, and the rows the authors excluded.
3. Run the recorded command and keep its output. If the command no longer exists, that is the finding — record the rename or the removal instead of inventing a replacement and calling it a reproduction.
4. Compare metric by metric against the published table and report each as within tolerance or as a gap with a number. An aggregate that hides which case failed is not a reproduction.
5. When it does not reproduce, localise the divergence in this order — data version, code version, seeds and sampling, then the reading of the protocol — and report the first one that differs.

## Deliver

A table of published against reproduced values with the tolerance, the command used and the artefact paths, plus a one-line verdict per case. Partial reproduction is stated as partial, with the part that reproduced named separately.

## Repository references

- `docs/guides/related_work_reproduction.md` — how the repository reproduces external work.
- `docs/dev/CATALOGO_METODOS.md` — the validation status of each method.
- `docs/guides/fluidsbench.md` — a benchmark with published numbers to be re-earned.
- `AGENTS.md` — what counts as evidence of an executed run.
