---
name: pinneapple-maxwell-field-verification
description: Select electromagnetic solver references and assess E/H fields against Maxwell equations.
license: Apache-2.0
---

# pinneapple-maxwell-field-verification

**Route** — method choice: `pinneapple-discover`; case setup: `pinneapple-cfd`; qualification: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect pp.em and pp.maxwell.maxwell_checks; specify SI units, phasor convention, frequency, constitutive media, BC/source and grid location.
2. Run suitable analytic or solver reference, residual/divergence and boundary/power checks; compare mesh resolution and material validity.
3. Do not conflate numerical reference with lab measurement.

## Deliver

EM case/conventions, field and reference checks, failed constraints and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/electromagnetics.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
