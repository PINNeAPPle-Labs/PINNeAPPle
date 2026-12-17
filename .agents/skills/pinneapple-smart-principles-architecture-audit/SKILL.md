---
name: pinneapple-smart-principles-architecture-audit
description: Assess use of the native geometry-token architecture inspired by published SMART principles.
license: Apache-2.0
---

# pinneapple-smart-principles-architecture-audit

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `ModulatedPositionalEncoding`, `GeometryTokenBlock`, `voxel_scaffold`, `GeometryTokenOperator` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Verify registry names geotokens and geometry_token_operator and actual independent GeometryTokenOperator code.
2. Check scaffold, conditioning, attention and independent queries against task requirements.
3. Distinguish the native implementation from proprietary SMART weights or exact reproduction, compare equal-budget baselines and held-out geometry errors.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/architectures/neural_operators/geotokens.py` — primary implementation and contract.
- `src/pinneapple_neural/architectures/neural_operators/registry.py` — implementation to read before citing it; check its public exports.
- `docs/strategy/LUMINARY_PIPELINE_VS_OURS.md` — companion context and evidence.
- `docs/guides/neural_operators.md` — companion context and evidence.
- `AGENTS.md` — repository conventions and evidence requirements.
