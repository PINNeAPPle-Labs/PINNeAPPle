---
name: pinneapple-inverse-problem-builder
description: Build inverse problems from solver results, PINNs, surrogate artifacts or callables and actual measurements.
license: Apache-2.0
---

# pinneapple-inverse-problem-builder

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use inverse selection.forward/build/check and Observations/Parameter to connect model inputs, outputs, bounds, units and noise.
2. Check all five required inputs and forward model domain; preserve measurement origin.
3. Test prediction at representative parameters and with independent sensors before estimating.

## Deliver

Complete inverse problem specification, forward compatibility, missing inputs and validation plan. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/22-unified-inverse-api.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/selection.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
