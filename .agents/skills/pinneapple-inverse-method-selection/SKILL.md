---
name: pinneapple-inverse-method-selection
description: Choose an inverse estimator after testing structural and practical identifiability.
license: Apache-2.0
---

# pinneapple-inverse-method-selection

**Route** — geometry preparation: the *geometry* skills (`pinneapple-cad-drawing-check`, `pinneapple-mesh-quality`); running the campaign: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use selection.select or solve_auto; review the identifiability rank, sensitivities, ambiguous parameter combinations and prior assumptions.
2. When unidentifiable, report the refusal and propose measurements/experiments to break degeneracy.
3. Compare selected estimator with reference/held-out measurements and calibrated intervals.

## Deliver

Estimator rationale, rank/sensitivity evidence, uncertainty, prior-dependent conclusions or refusal. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/23-automatic-inverse-method-selection.md` — primary workflow and evidence.
- `src/pinneapple_analysis/inverse_problems/selection.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
