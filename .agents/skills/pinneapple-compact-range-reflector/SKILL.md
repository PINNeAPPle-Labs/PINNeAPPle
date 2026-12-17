---
name: pinneapple-compact-range-reflector
description: Evaluate compact antenna range quiet-zone amplitude/phase performance and reflector/feed tradeoffs.
license: Apache-2.0
---

# pinneapple-compact-range-reflector

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use CompactRange/OffsetReflector evaluate and the physical-optics validation study; state band, polarization, quiet-zone geometry, feed taper and constraints.
2. Compare closed-form references and out-of-sample surrogate errors; re-evaluate selected reflector via PO.
3. Do not promise measured chamber performance.

## Deliver

Quiet-zone metrics, validation reference, tradeoff map, checked chosen design and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/compact_range.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/reflector/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
