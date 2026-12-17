---
name: pinneapple-history-aware-applicability
description: Evaluate applicability of models with loading history.
license: Apache-2.0
---

# pinneapple-history-aware-applicability

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `Trajectory`, `rms_distance`, `dtw_distance`, `frechet_distance`, `trajectory_distance` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Define trajectory variables, scales and policy.
2. Compare admissibility by path distances rather than terminal state only.
3. Check independent loading histories and preserve unknown scope.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_veriphysics/history_domain.py` — primary implementation and contract.
- `src/pinneapple_veriphysics/README.md` — package entry point: what it exposes and in what order to read it.
- `AGENTS.md` — repository conventions and evidence requirements.
