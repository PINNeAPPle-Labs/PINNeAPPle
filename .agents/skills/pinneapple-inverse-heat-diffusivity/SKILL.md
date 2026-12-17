---
name: pinneapple-inverse-heat-diffusivity
description: Recover 1D heat diffusivity from noisy measurements.
license: Apache-2.0
---

# pinneapple-inverse-heat-diffusivity

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `u_exact`, `identifiability_report`, `run_inverse_discovery` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Inspect identifiability report and forward solution assumptions.
2. Vary observation/noise conditions and compare known parameter recovery.
3. Report confounded estimates without unsupported precision.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_analysis/inverse_problems/heat_diffusivity.py` — primary implementation and contract.
- `src/pinneapple_analysis/README.md` — package entry point: what it exposes and in what order to read it.
- `AGENTS.md` — repository conventions and evidence requirements.
