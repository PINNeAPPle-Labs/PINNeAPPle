---
name: pinneapple-exchanger-cfd-screening
description: Screen heat-exchanger CFD results and compare heat duty.
license: Apache-2.0
---

# pinneapple-exchanger-cfd-screening

## Ground every claim

- Confirm the PINNeAPPle version, checkout/ref, required optional dependencies and actual device/runtime availability.
- Resolve the reference paths below relative to the PINNeAPPle checkout. Verify each path with `git ls-files`, `test -f` or a remote repository tool at the relevant ref, and open it before citing it. Inspect actual signatures, public exports and examples; never invent a path, method or configuration.
- Prefer existing implementations. If a dependency, capability, input, authorization or evidence is missing, state the blocker or out of scope. Do not infer that a tutorial, experimental implementation or successful smoke test is an approved engineering result.
- Confirm authorization and budget before downloading restricted or large data, executing external solvers, running remote/paid compute, modifying assets or accessing live equipment. Preserve originals and failures, and distinguish plans from executed work.

## Workflow

Start by inspecting the definitions of `verify_cfd`, `compare_heat_duty` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Inspect verify_cfd and compare_heat_duty.
2. Align reference duty, boundary conditions and mesh study.
3. Preserve numerical screening status and missing experimental evidence.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_veriphysics/exchanger_cfd.py` — primary implementation and contract.
- `src/pinneapple_veriphysics/surrogate_gates.py` — related implementation or package entry point.
- `AGENTS.md` — repository conventions and evidence requirements.
