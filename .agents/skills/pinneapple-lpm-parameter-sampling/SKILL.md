---
name: pinneapple-lpm-parameter-sampling
description: Sample and fingerprint LPM campaign parameter points reproducibly.
license: Apache-2.0
---

# pinneapple-lpm-parameter-sampling

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect designs and assign_splits.
2. Reject overlapping geometry/physics keys and invalid bounds, use the configured seed.
3. Verify train/val/test assignment and audit geometry-level separation if repeated geometries are present.

Inspect the actual source definitions for `fingerprint`, `designs`, `assign_splits` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Sampling manifest and coverage report. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/sampling.py` — primary implementation to inspect.
- `src/pinneapple/lpm/schema.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
