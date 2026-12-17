---
name: pinneapple-boundary-observation-operator
description: Map field models to Dirichlet values and Neumann normal derivatives at measured boundary sensors.
license: Apache-2.0
---

# pinneapple-boundary-observation-operator

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect BoundaryObsOperator signature and model coordinate inputs.
2. Verify sensor locations and outward unit normals, coordinate units and available gradients; compare a known analytical field and derivatives before using sparse observations in inversion.
3. Reject missing normals, unknown frames or unidentifiable parameters.

## Deliver

Observation operator contract, analytic cross-check and inverse measurement limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/boundary_observations.md` — primary workflow and evidence.
- `docs/guides/identifiability_calibration_inversion.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
