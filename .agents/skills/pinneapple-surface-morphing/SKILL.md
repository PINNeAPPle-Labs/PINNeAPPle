---
name: pinneapple-surface-morphing
description: Deform arbitrary surface meshes into a parameterized design space while rejecting invalid bodies.
license: Apache-2.0
---

# pinneapple-surface-morphing

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect geometry morphing API and original surface, coordinate frame/control lattice, allowed parameter range and zero-deformation identity.
2. Validate each morphed surface for topology, intersections, volume and boundary labels; retain original and reject nonphysical changes before CFD.

## Deliver

Original/variant identity, deformation parameters, geometric gate evidence and allowable region. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/geometry_morphing.md` — primary workflow and evidence.
- `docs/guides/geometry_constraints.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
