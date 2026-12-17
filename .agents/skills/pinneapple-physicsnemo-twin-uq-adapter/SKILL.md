---
name: pinneapple-physicsnemo-twin-uq-adapter
description: Wrap a compatible PhysicsNeMo model for PINNeAPPle uncertainty and twin workflows.
license: Apache-2.0
---

# pinneapple-physicsnemo-twin-uq-adapter

**Route** — offline training: `pinneapple-surrogate`; qualifying what the twin reports: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `is_physicsnemo_available`, `require_physicsnemo_model`, `PhysicsNemoModelAdapter`, `wrap_for_uq`, `build_digital_twin_for_model` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Inspect adapter feature and output shapes and dependency availability.
2. Compare raw and wrapped predictions.
3. Test twin replay and UQ independently without certifying weights.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/physicsnemo_bridge/adapters.py` — primary implementation and contract.
- `docs/guides/physicsnemo_trust.md` — guide; check that it still matches the code.
- `AGENTS.md` — repository conventions and evidence requirements.
