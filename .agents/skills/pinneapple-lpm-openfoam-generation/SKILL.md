---
name: pinneapple-lpm-openfoam-generation
description: Generate fixed-topology lid-driven cavity data for LPM training with OpenFOAM.
license: Apache-2.0
---

# pinneapple-lpm-openfoam-generation

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect case, run and collect for the 2-D cavity.
2. Verify positive dimensions and viscosity, admissible lid velocity and nx/ny resolution.
3. Run only if required binaries exist, then check extracted fields and preserve failed cases.

Inspect the actual source definitions for `case`, `collect`, `run` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

OpenFOAM campaign evidence and valid case list. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/openfoam.py` — primary implementation to inspect.
- `src/pinneapple/lpm/schema.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
