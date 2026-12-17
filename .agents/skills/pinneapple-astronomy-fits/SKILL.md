---
name: pinneapple-astronomy-fits
description: Import/export FITS astronomy fields with sky coordinates, units, time and provenance.
license: Apache-2.0
---

# pinneapple-astronomy-fits

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Use pinneapple_data.astro fits/units and inspect the optional astropy dependency.
2. Check FITS HDUs, WCS, coordinate convention, observation time, unit dimensions and license; roundtrip the artifact and compare pixels, metadata and conversions.
3. Refuse missing/ambiguous units or coordinates rather than guessing.

## Deliver

FITS schema/provenance, unit and WCS checks, roundtrip evidence and blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/astropy_fits.md` — primary workflow and evidence.
- `src/pinneapple_data/astro/fits.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
