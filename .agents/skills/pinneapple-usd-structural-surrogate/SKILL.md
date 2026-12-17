---
name: pinneapple-usd-structural-surrogate
description: Probe OpenUSD assets and use checked structural simulation plus grid-FNO for variant fields.
license: Apache-2.0
---

# pinneapple-usd-structural-surrogate

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect DesignSpace/usd_asset probe and structural pipeline, establish what the source asset actually represents and legal use.
2. Convert verified units/geometry to solver mesh, check CalculiX stress/displacement and mapping grid, train on held-out independent variants; distinguish demo asset from a certified structural component.

## Deliver

Asset/mesh identity, reference fidelity, field error and applicability check. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/usd_structural_surrogate.md` — primary workflow and evidence.
- `src/pinneapple_simulation/pipelines/usd_structural_surrogate/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
