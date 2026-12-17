---
name: pinneapple-domain-frames
description: Construct domains, coordinate frames and tagged interfaces for multiphysics problems before meshing or sampling.
license: Apache-2.0
---

# pinneapple-domain-frames

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

Check phase 02's current status and acceptance evidence in the program status file before promising full implementation. The phase guide demonstrates scope, not guaranteed deployment readiness.

## Workflow

1. Use pp.domain.Domain and its coordinate system/interface APIs from the current phase.
2. Specify axes, units, frame, bounds, tag selectors and interface orientation.
3. Test inside/outside points, geometric measure, frame round trips and interface conditions; never assume a named face maps to a coordinate boundary.

## Deliver

Domain contract, coordinate transform checks, boundary/interface mapping and verified construction snippet. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/02-unified-domain-api.md` — primary workflow and evidence.
- `src/pinneapple/domain.py` — specific implementation or companion example.
- `docs/program/status.json` — supporting scope, evidence or repository convention.
- `AGENTS.md` — supporting scope, evidence or repository convention.
