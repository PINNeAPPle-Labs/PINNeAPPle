---
name: pinneapple-pinn-multirestart
description: Manage seed-sensitive PINN runs with a NaN watchdog.
license: Apache-2.0
---

# pinneapple-pinn-multirestart

## Ground every claim

- Confirm the PINNeAPPle version, checkout/ref, required optional dependencies and actual device/runtime availability.
- Resolve the reference paths below relative to the PINNeAPPle checkout. Verify each path with `git ls-files`, `test -f` or a remote repository tool at the relevant ref, and open it before citing it. Inspect actual signatures, public exports and examples; never invent a path, method or configuration.
- Prefer existing implementations. If a dependency, capability, input, authorization or evidence is missing, state the blocker or out of scope. Do not infer that a tutorial, experimental implementation or successful smoke test is an approved engineering result.
- Confirm authorization and budget before downloading restricted or large data, executing external solvers, running remote/paid compute, modifying assets or accessing live equipment. Preserve originals and failures, and distinguish plans from executed work.

## Workflow

Start by inspecting the definitions of `MultiRestartConfig`, `RestartResult`, `MultiRestartResult`, `MultiRestartTrainer` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Predeclare seeds and equal restart budget.
2. Select only using validation metrics, retain divergent runs.
3. Evaluate the chosen model once on held-out points.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_neural/trainer/multistart.py` — primary implementation and contract.
- `src/pinneapple_neural/README.md` — related implementation or package entry point.
- `AGENTS.md` — repository conventions and evidence requirements.
