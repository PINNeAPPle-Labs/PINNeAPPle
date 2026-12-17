---
name: pinneapple-spatial-sampling-compatibility
description: Guard scientific comparisons against incompatible spatial sampling protocols.
license: Apache-2.0
---

# pinneapple-spatial-sampling-compatibility

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Construct SpatialReference and SamplingProtocol from actual coordinates and origins.
2. Compare reference frame, positions and units with require_compatible.
3. Refuse incompatible measurement comparisons rather than interpolate silently.

## Deliver

Compatibility decision and corrected sampling protocol. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/generic_simulation_spatial_guard.md` — primary workflow and evidence.
- `src/pinneapple_analysis/spatial_sampling.py` — related implementation or companion workflow.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
