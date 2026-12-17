---
name: pinneapple-meshgraphnet-fields
description: Train MeshGraphNet graph surrogates on mesh-based CFD or elasticity field data.
license: Apache-2.0
---

# pinneapple-meshgraphnet-fields

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect GraphDataBuilder/MeshGraphNet and actual graph representation; define node/edge features, coordinate units, boundary/load flags and time-step target.
2. Keep topology and geometry IDs, split complete cases/trajectories; evaluate per-node and QoI error on independent solver cases, test altered loads and outside-domain refusal.

## Deliver

Graph/feature specification, geometry split, field and QoI metrics and OOD verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/25_gnn_mesh.py` — primary workflow and evidence.
- `examples/validation/04_meshgraphnet_elasticity.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
