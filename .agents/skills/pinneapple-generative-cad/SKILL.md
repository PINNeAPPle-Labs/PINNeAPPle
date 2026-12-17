---
name: pinneapple-generative-cad
description: Turn mechanical requirements into a validated geometry intermediate representation and measured CAD solid.
license: Apache-2.0
---

# pinneapple-generative-cad

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pp.generate_part and GeometrySpec/compile_spec/geometry_gate; elicit dimensions and tolerances, constrain allowed operations and parameters.
2. Verify kernel output and independent dimensions/volume, reject invalid topology and repair only with evidence.
3. Do not execute LLM-proposed source or claim unrun remote inference.

## Deliver

Validated IR, CAD file/measurement checks, unresolved requirements and repair results. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/generative_cad.md` — primary workflow and evidence.
- `src/pinneapple_design/generative/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
