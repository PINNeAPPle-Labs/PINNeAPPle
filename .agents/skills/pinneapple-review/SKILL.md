---
name: pinneapple-review
description: Review a physics-AI script, notebook or claim against the checks that catch the usual failures: leakage, units, envelope, baseline, independent test set and evidence of execution. Use before a result leaves the team, or when someone hands you a model to trust.
license: Apache-2.0
---

# pinneapple-review

**Route** — this is a cross-cutting entry point: `pinneapple-discover` answers what the library can do, `pinneapple-veriphysics` answers whether a result may be used, and a specific workflow has its own skill in the catalog.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Leakage: are train and test separated by geometry, machine, site or time, and is that separation enforced in code rather than by convention? Interpolation between identical shapes is not generalisation.
2. Units and frames: the unit of the target, the coordinate frame of the inputs, and normalisation statistics taken from the training split only.
3. Envelope: does every prediction fall inside the domain the model was fitted and validated on? A number outside it needs the qualification layer, not a footnote.
4. Baseline: is there one at matched budget, and is it the right one — a physics solver, persistence, or a simple regression rather than a weaker network.
5. Evidence of execution: a command, a result file and a seed. A table pasted into a notebook with no producing code is a claim, not a result.

## Deliver

The checklist with a verdict per line — pass, fail, or not checkable — each with the file and line it rests on, and for every open item the smallest experiment that would settle it. The summary names the blocking item rather than counting warnings.

## Repository references

- `src/pinneapple_data/leakage.py` — the leakage checks the library already implements.
- `src/pinneapple_catalog/methods.py` — which methods are validated and which are only tested.
- `docs/guides/pp_validate.md` — the validation entry point and its outputs.
- `AGENTS.md` — the rules a claim has to satisfy before it leaves the repository.
