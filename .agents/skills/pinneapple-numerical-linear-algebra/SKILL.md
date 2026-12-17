---
name: pinneapple-numerical-linear-algebra
description: Select and assess linear algebra, iterative solvers, spectral/modal reduction and classical numerical method families.
license: Apache-2.0
---

# pinneapple-numerical-linear-algebra

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pp.linalg and pp.solvers.families after checking matrix dimensions, symmetry/definiteness, conditioning and sparsity.
2. Compare appropriate direct and iterative solvers on a known reference with residual, iteration count and tolerance; check modes/POD against energy and held-out data.
3. Catalog presence is not numerical validation.

## Deliver

Solver choice, assumptions, condition estimate, residual/error, iterations and method status. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/08-numerical-and-algebraic-methods.md` — primary workflow and evidence.
- `src/pinneapple_analysis/linalg.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
