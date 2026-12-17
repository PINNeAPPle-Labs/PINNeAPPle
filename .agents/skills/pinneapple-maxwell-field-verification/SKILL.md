---
name: pinneapple-maxwell-field-verification
description: Select electromagnetic solver references and assess E/H fields against Maxwell equations.
license: Apache-2.0
---

# pinneapple-maxwell-field-verification

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect pp.em and pp.maxwell.maxwell_checks; specify SI units, phasor convention, frequency, constitutive media, BC/source and grid location.
2. Run suitable analytic or solver reference, residual/divergence and boundary/power checks; compare mesh resolution and material validity.
3. Do not conflate numerical reference with lab measurement.

## Deliver

EM case/conventions, field and reference checks, failed constraints and applicability. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/electromagnetics.md` — primary workflow and evidence.
- `src/pinneapple_simulation/electromagnetics/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
