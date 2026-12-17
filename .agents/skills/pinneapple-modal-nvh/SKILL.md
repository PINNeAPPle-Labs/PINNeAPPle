---
name: pinneapple-modal-nvh
description: Analyze structural vibration modes and harmonic response, damping and validated modal surrogate sweeps.
license: Apache-2.0
---

# pinneapple-modal-nvh

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect modal_fem solve_modes/harmonic_response and material/BC assumptions.
2. Check mesh/refinement and natural frequencies with closed-form cantilever or independent measurement, report damping model and response frequency grid.
3. Separate static, modal and transient fidelity; reject out-of-domain frequency claims.

## Deliver

Modal frequencies/errors, response curve, damping assumptions, reference and validation limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/nvh.md` — primary workflow and evidence.
- `src/pinneapple_simulation/numerical_solvers/modal_fem.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
