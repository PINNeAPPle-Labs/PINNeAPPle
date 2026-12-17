---
name: pinneapple-engineering-asset-registry
description: Save and retrieve versioned engineering artifacts with content hashes and traceable dependency graph.
license: Apache-2.0
---

# pinneapple-engineering-asset-registry

**Route** — the workflow being operated: `pinneapple-discover`; the repository rules: `AGENTS.md`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use artifact .ppx save/load and artifact_index digest/dependencies/graph/verify; define artifact kind and metadata, hash each member and preserve parents.
2. Reopen and verify checksums before consumption; reject tampered or unsafe rebuilds.
3. Do not store proprietary inputs without authorization.

## Deliver

Artifact IDs, content digests, graph, integrity results and recovery instructions. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/41-engineering-asset-registry.md` — primary workflow and evidence.
- `src/pinneapple_core/artifact.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
