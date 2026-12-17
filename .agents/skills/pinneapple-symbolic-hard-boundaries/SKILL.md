---
name: pinneapple-symbolic-hard-boundaries
description: Compile symbolic differential residuals and enforce hard versus soft boundary conditions in PINNs.
license: Apache-2.0
---

# pinneapple-symbolic-hard-boundaries

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect SymbolicPDE, HardBC and NeumannBC contracts and the Poisson example.
2. Check signs and coordinate derivative order, verify exact Dirichlet construction and independent Neumann residual; compare analytic solution and interior PDE error.
3. Hard BC on one condition does not verify all other conditions.

## Deliver

Equation compiler contract, boundary/interior evidence and independent error. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `templates/02_symbolic_pde.py` — primary workflow and evidence.
- `docs/guides/pinn_validation.md` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
