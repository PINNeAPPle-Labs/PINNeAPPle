---
name: pinneapple-lpm-native-validation
description: Create a native VeriPhysics validation case for an LPM campaign.
license: Apache-2.0
---

# pinneapple-lpm-native-validation

**Route** — building or training the model itself: the *models* and *simulation* skills; method choice: `pinneapple-discover`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect evaluate and ValidationCase contract, including checkpoint hash.
2. Record measured holdout metrics versus declared gate.
3. Do not treat the same solver's holdout as independent physical evidence or automatically approve the model.
4. Require separate reference and authorized review.

Inspect the actual source definitions for `evaluate` before choosing entry points; some may be support functions or types, not stable public APIs.

## Deliver

Native validation evidence and scope. Include the installed version, data/reference origin and actual gate output or execution status where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `src/pinneapple/lpm/native_validation.py` — primary implementation to inspect.
- `src/pinneapple/lpm/gates.py` — implementation to read before citing it; check its public exports.
- `AGENTS.md` — repository conventions, evidence requirements and public API routing.
