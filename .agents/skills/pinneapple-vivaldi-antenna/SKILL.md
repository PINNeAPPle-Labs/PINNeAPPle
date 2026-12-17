---
name: pinneapple-vivaldi-antenna
description: Evaluate parametric Vivaldi antenna designs with external electromagnetic FEM, surrogate and verified design constraints.
license: Apache-2.0
---

# pinneapple-vivaldi-antenna

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect antenna bounds/ava/runner/checks modules and EMerge installation; set frequencies, polarization, dimensions, reference conditions and target.
2. Check S-parameters, gain, passivity, dimensions and mesh convergence per row; compare independent variants, recheck selected designs with the solver.
3. Label missing runs.

## Deliver

Verified design candidates, frequency sweep, checks, held-out errors, solver evidence and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/antenna_design.md` — primary workflow and evidence.
- `examples/use_cases/antennas/vivaldi_2to4ghz.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
