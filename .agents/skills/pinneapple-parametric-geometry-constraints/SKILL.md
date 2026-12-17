---
name: pinneapple-parametric-geometry-constraints
description: Generate physically admissible geometry variants using declared parametric constraints and reproducible hashes.
license: Apache-2.0
---

# pinneapple-parametric-geometry-constraints

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pp.geometries.info/build/params_hash and Constraint/GeometrySpec; declare parameter units, bounds and relations.
2. Reject invalid combinations before meshing, measure geometry and compare deterministic digest of same recipe; report estimated vs sourced dimensions.

## Deliver

Valid bounds/relations, parameter hashes, mesh/solid checks and rejected combinations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geometry_constraints.md` — primary workflow and evidence.
- `src/pinneapple_design/geometry_library/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
