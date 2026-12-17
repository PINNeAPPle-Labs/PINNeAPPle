---
name: pinneapple-fmu-modelica
description: Import or test FMI/FMUs in a compatible runtime for simulation and training data generation.
license: Apache-2.0
---

# pinneapple-fmu-modelica

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect simulate_fmu/fmu_to_upd and FMU metadata, FMI version, CS vs ME interface, model variables/units and default experiment.
2. Only load authorized trusted FMUs; preserve solver/time-step and verify termination/finite outputs and a reference trajectory where available.
3. Prior compatibility table is not this run.

## Deliver

FMU identity, version/compatibility, interface/time settings, trajectory checks and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/fmi_compatibility.md` — primary workflow and evidence.
- `examples/modelica/fmi_compatibility.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
