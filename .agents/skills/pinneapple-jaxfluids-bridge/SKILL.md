---
name: pinneapple-jaxfluids-bridge
description: Probe JAX-Fluids integration for differentiable compressible cases and verify gradients.
license: Apache-2.0
---

# pinneapple-jaxfluids-bridge

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the documented bridge, supported cases and external license boundary; use the separately installed solver without copying restricted code.
2. Verify backend availability, config, units, numerical convergence and reference quantities; compare autodiff gradient with finite differences when appropriate.
3. Report unsupported cases and do not claim generic differentiable CFD.

## Deliver

Bridge version, run configuration/logs, numerical and gradient tests, scope. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/jaxfluids.md` — primary workflow and evidence.
- `src/pinneapple_simulation/external_solvers/jaxfluids.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
