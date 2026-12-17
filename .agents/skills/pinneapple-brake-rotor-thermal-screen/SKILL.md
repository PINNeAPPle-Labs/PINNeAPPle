---
name: pinneapple-brake-rotor-thermal-screen
description: Screen vented brake-rotor thermal tradeoffs with fin-array approximation.
license: Apache-2.0
---

# pinneapple-brake-rotor-thermal-screen

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

Start by inspecting the definitions of `RotorDesign`, `profile_params`, `rotor_temperature_c`, `thermal_resistance_k_w`, `vane_temperature_at_radial_position_c` in the primary source. These are source anchors, not a promise of public exports in the installed release.

1. Verify geometry and load assumptions.
2. Compare resistance and radial temperature, label simplified thermal screening not vehicle safety validation.

## Deliver

Provide the configured task, checked assumptions and inputs, exact source/version, and observed results for the comparisons or checks above. Include independent reference or test identity, measured quantities and tolerances when applicable, rejected cases, and limitations. If execution was not possible, deliver a bounded plan with the missing prerequisites instead of fabricated outputs.

## Repository references

- `src/pinneapple_design/surrogate_inverse/brake_rotor.py` — primary implementation and contract.
- `src/pinneapple_analysis/uncertainty/tolerance.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions and evidence requirements.
