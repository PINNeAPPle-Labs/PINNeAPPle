---
name: pinneapple-lpm-geometry-validity
description: Reject invalid generated geometry before LPM dataset creation.
license: Apache-2.0
---

# pinneapple-lpm-geometry-validity

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect check_cloud, check_surface and check_design.
2. Test coordinate scale, degenerate cells and surface consistency against declared geometry.
3. Use require to reject invalid designs before they become reference samples.

Inspect the actual source definitions for `GeometryRejected`, `check_cloud`, `check_surface`, `check_design`, `require` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Per-design quality diagnostics and rejected geometries. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple_neural/lpm_stages/validity.py` — primary implementation to inspect.
- `src/pinneapple_neural/lpm_stages/dataset.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
