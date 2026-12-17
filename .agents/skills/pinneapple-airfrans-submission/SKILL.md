---
name: pinneapple-airfrans-submission
description: Run a reproducible AirfRANS model campaign for official FluidsBench scoring and packaging.
license: Apache-2.0
---

# pinneapple-airfrans-submission

## Ground every claim

- Confirm the PINNeAPPle installation version and, where available, the checkout/ref. The wheel and development branch may differ.
- Treat the repository paths below as candidates: resolve them relative to the PINNeAPPle checkout (not the user's project), use `git ls-files` / `test -f` or a remote repository tool at the relevant ref, and open each file before citing it. Inspect actual API signatures and examples; never invent a path or claim availability from memory.
- Use existing library implementations. If a capability, version, input, required dependency, physical evidence or permission is missing, report the blocker or out of scope. Do not assume a smoke run, tutorial, catalog entry or visual output is validated.
- Confirm budget and authorization before downloading assets, invoking paid/remote compute, large training, live equipment, or external solvers. Keep originals intact, preserve failures, and report actual run/test status.

## Workflow

1. Inspect the airfrans_benchmark CLI stages prepare/train/predict/submit and CampaignSpec; pin dataset/split/support digests.
2. Use the published scorer on declared entities with mapping coverage and no test tuning, retain toolchain results.
3. Submission requires author authorization; never create a leaderboard claim from a local unvalidated package.

## Deliver

Campaign manifest, official-validator status, held-out metrics, support mapping and packaging blockers. Include the installed version, data/reference origin and actual gate output where applicable. If execution is not possible, label the result as an unexecuted plan and list the missing evidence.

## Repository references

- `docs/guides/airfrans_fluidsbench.md` — primary workflow and evidence.
- `src/pinneapple_simulation/pipelines/airfrans_benchmark/__init__.py` — specific implementation or companion example.
- `AGENTS.md` — supporting scope, evidence or repository convention.
