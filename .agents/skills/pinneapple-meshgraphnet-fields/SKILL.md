---
name: pinneapple-meshgraphnet-fields
description: Train MeshGraphNet graph surrogates on mesh-based CFD or elasticity field data.
license: Apache-2.0
---

# pinneapple-meshgraphnet-fields

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect GraphDataBuilder/MeshGraphNet and actual graph representation; define node/edge features, coordinate units, boundary/load flags and time-step target.
2. Keep topology and geometry IDs, split complete cases/trajectories; evaluate per-node and QoI error on independent solver cases, test altered loads and outside-domain refusal.

## Deliver

Graph/feature specification, geometry split, field and QoI metrics and OOD verdict. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/25_gnn_mesh.py` — primary workflow and evidence.
- `examples/validation/04_meshgraphnet_elasticity.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
