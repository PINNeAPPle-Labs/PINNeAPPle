---
name: pinneapple-astronomy-fits
description: Import/export FITS astronomy fields with sky coordinates, units, time and provenance.
license: Apache-2.0
---

# pinneapple-astronomy-fits

**Route** — training once the data is audited: `pinneapple-surrogate`; producing simulation data that does not exist yet: `pinneapple-cfd`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Use pinneapple_data.astro fits/units and inspect the optional astropy dependency.
2. Check FITS HDUs, WCS, coordinate convention, observation time, unit dimensions and license; roundtrip the artifact and compare pixels, metadata and conversions.
3. Refuse missing/ambiguous units or coordinates rather than guessing.

## Deliver

FITS schema/provenance, unit and WCS checks, roundtrip evidence and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/astropy_fits.md` — primary workflow and evidence.
- `src/pinneapple_data/astro/fits.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
