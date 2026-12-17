---
name: pinneapple-compact-range-reflector
description: Evaluate compact antenna range quiet-zone amplitude/phase performance and reflector/feed tradeoffs.
license: Apache-2.0
---

# pinneapple-compact-range-reflector

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use CompactRange/OffsetReflector evaluate and the physical-optics validation study; state band, polarization, quiet-zone geometry, feed taper and constraints.
2. Compare closed-form references and out-of-sample surrogate errors; re-evaluate selected reflector via PO.
3. Do not promise measured chamber performance.

## Deliver

Quiet-zone metrics, validation reference, tradeoff map, checked chosen design and limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/compact_range.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/reflector/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
