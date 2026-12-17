---
name: pinneapple-periodic-em-unit-cell
description: Benchmark periodic EM unit-cell frequency/scan surrogate and equal-reference-budget optimization.
license: Apache-2.0
---

# pinneapple-periodic-em-unit-cell

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect TCDACell/simulate and periodic benchmark APIs, define lattice, Floquet phase, ports, frequency/scan and EMerge availability.
2. Check active reflection/passivity and held-out cell response, compare FNO vs Bayesian optimization at same solver budget and rerun final design with reference.

## Deliver

Cell geometry/settings, field/map errors, equal-budget results and checked design. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/unit_cell_benchmark.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/periodic/tcda.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
