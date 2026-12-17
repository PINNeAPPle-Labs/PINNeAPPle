---
name: pinneapple-domain-frames
description: Construct domains, coordinate frames and tagged interfaces for multiphysics problems before meshing or sampling.
license: Apache-2.0
---

# pinneapple-domain-frames

**Route** — running the campaign: `pinneapple-cfd`; training on the resulting meshes or fields: `pinneapple-surrogate`; design optimisation on top: the *design* skills.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.domain.Domain and its coordinate system/interface APIs from the current phase.
2. Specify axes, units, frame, bounds, tag selectors and interface orientation.
3. Test inside/outside points, geometric measure, frame round trips and interface conditions; never assume a named face maps to a coordinate boundary.

## Deliver

Domain contract, coordinate transform checks, boundary/interface mapping and verified construction snippet. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/02-unified-domain-api.md` — primary workflow and evidence.
- `src/pinneapple/domain.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
