---
name: pinneapple-lpm-morphed-mesh-family
description: Construct LPM design variants from a supplied base mesh.
license: Apache-2.0
---

# pinneapple-lpm-morphed-mesh-family

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `vertex_normals`, `MorphFamily`, `morph_family`, `validity_gate` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Check license, topology, units and requested morph variables.
2. Test vertex normals and validity gates on each variation.
3. Reject invalid meshes rather than treating them as training error.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/lpm_stages/geometry.py` — primary implementation and contract.
- `docs/guides/lpm_pipeline.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions and evidence requirements.
