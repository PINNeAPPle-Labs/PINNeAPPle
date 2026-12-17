---
name: pinneapple-boundary-observation-operator
description: Map field models to Dirichlet values and Neumann normal derivatives at measured boundary sensors.
license: Apache-2.0
---

# pinneapple-boundary-observation-operator

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect BoundaryObsOperator signature and model coordinate inputs.
2. Verify sensor locations and outward unit normals, coordinate units and available gradients; compare a known analytical field and derivatives before using sparse observations in inversion.
3. Reject missing normals, unknown frames or unidentifiable parameters.

## Deliver

Observation operator contract, analytic cross-check and inverse measurement limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/boundary_observations.md` — primary workflow and evidence.
- `docs/guides/identifiability_calibration_inversion.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
