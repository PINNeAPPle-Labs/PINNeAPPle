---
name: pinneapple-external-field-certificate
description: Create a physics certificate for an external prediction field.
license: Apache-2.0
---

# pinneapple-external-field-certificate

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect Problem and verify in the documented certificate interface.
2. Provide correct axes, units, field and PDE.
3. Record residual checks, worst points and sources of thresholds without asserting certification beyond scope.

## Deliver

Field certificate and unresolved evidence. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/verification_service.md` — primary workflow and evidence.
- `src/pinneapple_analysis/trust/certificate.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
