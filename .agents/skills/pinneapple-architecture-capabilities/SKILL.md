---
name: pinneapple-architecture-capabilities
description: Screen model architectures by input kinds, dimensions, topology, physics loss and measured cost.
license: Apache-2.0
---

# pinneapple-architecture-capabilities

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.models.capabilities/find/explain and check unclassified registrants and installed backends.
2. Filter without relaxing requirements; check family-specific input shape and model construction probe.
3. Compare measured costs with device/batch and distinguish available, compatible, tested and validated.

## Deliver

Ranked compatible candidates, excluded reasons, verified signatures and resource estimates. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/13-architecture-capability-registry.md` — primary workflow and evidence.
- `src/pinneapple_neural/architectures/capabilities.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
