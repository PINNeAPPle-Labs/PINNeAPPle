---
name: pinneapple-gaussian-process-thermal
description: Build and verify a GP surrogate for thermal convection or heat-sink scalar temperature rise.
license: Apache-2.0
---

# pinneapple-gaussian-process-thermal

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the fin-convection example and GP surrogate, declare power, conductivity, convection coefficient, thickness and units.
2. Compare raw vs physically transformed inputs on independent designs, check temperature-rise linearity in power and monotonic relationships, calibrate intervals and guard input range.

## Deliver

GP parameters, independent error/intervals, physics relations and decision. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `examples/validation/08_gaussian_process_fin_convection.py` — primary workflow and evidence.
- `docs/guides/estimators.md` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
