---
name: pinneapple-spatial-sampling-compatibility
description: Guard scientific comparisons against incompatible spatial sampling protocols.
license: Apache-2.0
---

# pinneapple-spatial-sampling-compatibility

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Construct SpatialReference and SamplingProtocol from actual coordinates and origins.
2. Compare reference frame, positions and units with require_compatible.
3. Refuse incompatible measurement comparisons rather than interpolate silently.

## Deliver

Compatibility decision and corrected sampling protocol. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/generic_simulation_spatial_guard.md` — primary workflow and evidence.
- `src/pinneapple_analysis/spatial_sampling.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
