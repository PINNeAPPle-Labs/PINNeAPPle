---
name: pinneapple-direct-surrogate-api
description: Construct, train and persist a supported model directly through pp.surrogate using its representation contract.
license: Apache-2.0
---

# pinneapple-direct-surrogate-api

**Route** — choosing which architecture fits the data: `pinneapple-discover`; auditing the data first: `pinneapple-data`; qualifying the trained model: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect Representation and compatibility before build; select a model by actual input kind, shape and output fields.
2. Train/evaluate with a real split and checked batches, run predict, save/load and export where supported; compare restored/exported outputs.
3. Synthetic smoke tensors demonstrate interface only, not accuracy.

## Deliver

Model contract, train/test evidence, checkpoint and export parity, actual limitations. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/program/usage/12-unified-surrogate-api.md` — primary workflow and evidence.
- `src/pinneapple_neural/surrogate_interface.py` — specific implementation or companion example.
- `docs/program/status.json` — reference file.
- `AGENTS.md` — repository conventions and evidence requirements.
