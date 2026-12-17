---
name: pinneapple-fmu-modelica
description: Import or test FMI/FMUs in a compatible runtime for simulation and training data generation.
license: Apache-2.0
---

# pinneapple-fmu-modelica

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect simulate_fmu/fmu_to_upd and FMU metadata, FMI version, CS vs ME interface, model variables/units and default experiment.
2. Only load authorized trusted FMUs; preserve solver/time-step and verify termination/finite outputs and a reference trajectory where available.
3. Prior compatibility table is not this run.

## Deliver

FMU identity, version/compatibility, interface/time settings, trajectory checks and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/fmi_compatibility.md` — primary workflow and evidence.
- `examples/modelica/fmi_compatibility.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
