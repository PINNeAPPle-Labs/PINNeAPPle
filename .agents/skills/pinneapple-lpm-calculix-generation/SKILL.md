---
name: pinneapple-lpm-calculix-generation
description: Generate linear-elastic C3D8 cantilever data for LPM training with CalculiX.
license: Apache-2.0
---

# pinneapple-lpm-calculix-generation

**Route** — training a surrogate on the campaign output: `pinneapple-surrogate`; qualifying the result: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect build, parse_dat, collect and run.
2. Verify element counts, positive geometry and Young modulus, admissible Poisson ratio and applied load.
3. Check nodal displacement counts and solver status before accepting fields.

Inspect the actual source definitions for `build`, `parse_dat`, `collect`, `run` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

CalculiX case manifest and status. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/calculix.py` — primary implementation to inspect.
- `src/pinneapple/lpm/schema.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
