---
name: pinneapple-physics-loss-diagnostics
description: Diagnose PINN and hybrid physics loss term imbalance, gradients and weighting strategies.
license: Apache-2.0
---

# pinneapple-physics-loss-diagnostics

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.losses terms, LossTracker and registered balancers.
2. Separate residual, boundary, initial, conservation, symmetry and supervised contributions with units/scales; compare gradient norms and weights across steps.
3. Diagnose dominant/negligible terms and monitor independent BC/PDE errors; do not weaken required physics for a prettier curve.

## Deliver

Per-term loss/gradient table, intervention rationale, before/after independent checks. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/16-loss-factory.md` — primary workflow and evidence.
- `src/pinneapple/losses.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
