---
name: pinneapple-airfrans-submission
description: Run a reproducible AirfRANS model campaign for official FluidsBench scoring and packaging.
license: Apache-2.0
---

# pinneapple-airfrans-submission

**Route** — the workflow a benchmark scores: `pinneapple-surrogate`; the verification layer: `pinneapple-veriphysics`.

## Evidence rules

1. Confirm the installed version and the checkout/ref before describing behaviour: the wheel and the branch may differ.
2. Resolve every path below against a PINNeAPPle checkout, open it, and never cite a path, symbol or configuration from memory.
3. Prefer existing implementations; a smoke run, a tutorial or a catalog entry is not a validated result.
4. Get the user's authorization before downloads, external solvers, large training, paid compute or live equipment.
5. Report the blocker when a dependency, input or piece of evidence is missing; never substitute physics or fabricate output.

The full evidence policy is `AGENTS.md` in a PINNeAPPle checkout (sections *Tests and lint* and *Never do*).

## Workflow

1. Inspect the airfrans_benchmark CLI stages prepare/train/predict/submit and CampaignSpec; pin dataset/split/support digests.
2. Use the published scorer on declared entities with mapping coverage and no test tuning, retain toolchain results.
3. Submission requires author authorization; never create a leaderboard claim from a local unvalidated package.

## Deliver

Campaign manifest, official-validator status, held-out metrics, support mapping and packaging blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/airfrans_fluidsbench.md` — primary workflow and evidence.
- `src/pinneapple_simulation/pipelines/airfrans_benchmark/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — repository conventions and evidence requirements.
