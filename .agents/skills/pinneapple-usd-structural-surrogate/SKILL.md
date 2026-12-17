---
name: pinneapple-usd-structural-surrogate
description: Probe OpenUSD assets and use checked structural simulation plus grid-FNO for variant fields.
license: Apache-2.0
---

# pinneapple-usd-structural-surrogate

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect DesignSpace/usd_asset probe and structural pipeline, establish what the source asset actually represents and legal use.
2. Convert verified units/geometry to solver mesh, check CalculiX stress/displacement and mapping grid, train on held-out independent variants; distinguish demo asset from a certified structural component.

## Deliver

Asset/mesh identity, reference fidelity, field error and applicability check. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/usd_structural_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/pipelines/usd_structural_surrogate/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
