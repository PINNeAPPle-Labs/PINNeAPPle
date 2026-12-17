---
name: pinneapple-navigate
description: Find where a capability lives in the 52 packages before writing code: the module map, the layer rules, the public surface and the guides index. Use for "where is this implemented", "is this public", "which package owns this", or before an agent guesses an import path.
license: Apache-2.0
---

# pinneapple-navigate

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Choose the folder in the module map — nine folders, each named for what the packages in it do — then open the README of the candidate package. The map says where to look; the README says what the package exposes.
2. Check who may import whom before adding a dependency between packages. A layering violation is a design decision, not an import to fix later.
3. Use the public surface deliberately: the names in `pp.__all__` are the front door, `pp.advanced.<alias>` reaches every package from the top level, and everything else is internal and may move. `docs/api_stability.md` says which class a name belongs to.
4. Search the documentation index and the usage guide before reading source: the workflow you need may already be written down with a block that runs.
5. Cite what you found as `path:line` and state whether it is public, experimental or internal.

## Deliver

The module and import path, its stability class, the guide or example that already uses it, and the layer rules it has to respect. If the capability has no home in the tree, say so instead of inventing a package.

## Repository references

- `docs/architecture/module_map.md` — the nine folders and the rules behind them.
- `docs/architecture/package_layers.md` — who may import whom.
- `src/pinneapple/advanced.py` — the alias table that reaches every package.
- `docs/api_stability.md` — core versus experimental, package by package.
- `docs/SUMMARY.md` — the documentation index.
- `AGENTS.md` — where a new capability is expected to live.
