---
name: pinneapple-modal-nvh
description: Analyze structural vibration modes and harmonic response, damping and validated modal surrogate sweeps.
license: Apache-2.0
---

# pinneapple-modal-nvh

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect modal_fem solve_modes/harmonic_response and material/BC assumptions.
2. Check mesh/refinement and natural frequencies with closed-form cantilever or independent measurement, report damping model and response frequency grid.
3. Separate static, modal and transient fidelity; reject out-of-domain frequency claims.

## Deliver

Modal frequencies/errors, response curve, damping assumptions, reference and validation limits. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/nvh.md` — primary workflow and evidence.
- `src/pinneapple_simulation/numerical_solvers/modal_fem.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
