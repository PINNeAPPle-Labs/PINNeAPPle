# Torch-enabled suite on PR #3730 head (2026-12-18)

Evidence for #3731. The adaptive campaign work in #3730 is still a draft, so this is a measurement of its head, not an
acceptance.

## Environment and target

| | |
|---|---|
| commit | `10c44f6887ec2f88bed6f6f1b5f6db53cf4f3398` (`feat/adaptive-surrogate-campaign-and-check-evidence`) |
| machine | macOS, Apple silicon (arm64) |
| Python | 3.11.16 |
| torch | 2.16.0 |
| numpy | 2.4.6 |
| optuna | 5.1.0 |
| pytest | 9.2.0 |

The interpreter is the virtualenv that carries the published `pinneapple[mcp]==1.1.1` plus `pytest` and `optuna`. The
checkout's root `conftest.py` puts that checkout's `src/` first on `sys.path`, so the run exercised the PR's code, not
the installed 1.1.1: the base of the branch predates the 1.1.1 patch, which is why one test fails below.

## Command

```bash
python -m pytest -o addopts="" -q -p no:cacheprovider --junitxml=suite-3730.xml \
  tests/test_arena_nas.py tests/test_artifact_registry.py tests/test_auto_surrogate.py \
  tests/test_case_surrogate_pipeline.py tests/test_data_registry.py tests/test_fieldbench.py \
  tests/test_fieldbench_experiment.py tests/test_fieldbench_geometry.py tests/test_fieldbench_memory.py \
  tests/test_fieldbench_open_dataset.py tests/test_fieldbench_operators.py tests/test_fieldbench_presets.py \
  tests/test_fieldbench_tabular.py tests/test_fieldbench_vtk.py tests/test_physics_data_registry.py \
  tests/test_structural_integration.py tests/test_surrogate_campaign.py \
  tests/test_surrogate_campaign_sampling.py tests/test_surrogate_campaign_training.py \
  tests/test_surrogate_campaign_verification.py
```

The last two files are added by the PR itself; `test_surrogate_campaign*.py` are rewritten by it.

## Result

```
1 failed, 172 passed, 5 skipped in 23.33s
```

178 collected, 0 errors.

## The one failure is the branch's stale base, not the PR

```
FAILED tests/test_data_registry.py::test_both_sources_are_in_one_list_with_a_licence_and_a_citation
AssertionError: lpm_shift_wing   # Entry(...).licence == ""
```

The PR head still carries the pre-1.1.1 manifest entry (`9d6bbccb…` for `models/lpm_shift_wing/model_card.json`), which
`07d61c34f` fixed on main and `v1.1.1` ships. The PR's own diff touches 15 files — `.github/workflows/tests.yml`, three
changelog fragments, one doc page, `pinneapple/surrogate.py`, `pinneapple_arena/fieldbench/tuning.py`,
`pinneapple_arena/nas.py`, `pinneapple_neural/{_campaign_sampling,auto_surrogate}.py`,
`pinneapple_neural/trainer/adaptive_sweep.py` and the four campaign test files — none of them a zoo asset. Rebasing onto
current main is expected to clear it; this run did not rebase.

## What the run says about the campaign behaviour

The PR's own suites are green, and the optional backend was exercised for real rather than skipped:

- `SamplingTests::test_optuna_integration_when_installed` — Optuna installed, study ran.
- `SamplingTests::test_missing_optuna_fallback_never_claims_tpe` — the deterministic fallback does not report itself as TPE.
- `test_surrogate_campaign_training::test_adaptive_field_search_with_measured_gate_and_frozen_test` — adaptive search with
  a measured gate and a frozen test.
- `VerificationTests` (3) and `CampaignTests` (5) — the check-evidence and campaign contracts the PR rewrites.
- `SamplingTests` 6 of 6, `FieldProtocolTests` 2 of 2.

## Per file

| ok | skip | fail | file |
|---|---|---|---|
| 5 | 0 | 0 | `test_arena_nas.py` |
| 7 | 1 | 0 | `test_artifact_registry.py` |
| 20 | 0 | 0 | `test_auto_surrogate.py` |
| 10 | 0 | 0 | `test_case_surrogate_pipeline.py` |
| 12 | 0 | 1 | `test_data_registry.py` |
| 24 | 0 | 0 | `test_fieldbench.py` |
| 11 | 2 | 0 | `test_fieldbench_experiment.py` |
| 10 | 0 | 0 | `test_fieldbench_geometry.py` |
| 12 | 0 | 0 | `test_fieldbench_memory.py` |
| 11 | 0 | 0 | `test_fieldbench_open_dataset.py` |
| 18 | 0 | 0 | `test_fieldbench_operators.py` |
| 6 | 0 | 0 | `test_fieldbench_presets.py` |
| 1 | 0 | 0 | `test_physics_data_registry.py` |
| 2 | 0 | 0 | `test_structural_integration.py` |
| 7 | 0 | 0 | `test_surrogate_campaign.py` (`CampaignTests` 5, `FieldProtocolTests` 2) |
| 6 | 0 | 0 | `test_surrogate_campaign_sampling.py` (`SamplingTests`) |
| 7 | 0 | 0 | `test_surrogate_campaign_training.py` |
| 3 | 0 | 0 | `test_surrogate_campaign_verification.py` (`VerificationTests`) |

Skips are the declared optional backends: `onnx` export extra, `physicsnemo` twice, and the two modules gated on
`sklearn` and `pyvista` at collection.

## What this does not settle

- The implementation review itself, which is a person's job, not a test run's.
- The full repository suite; this is the surrogate/structural/benchmark surface.
- GPU, Linux and Windows runs, and a clean install of the artifacts.
- No benchmark accuracy or competition claim: these are regressions.

## Rebased onto main, and run again

Rebased `feat/adaptive-surrogate-campaign-and-check-evidence` onto main `134fdd5c6` (three commits, no conflicts), then
added one lint-only commit: `ruff` reported `I001` import ordering in `pinneapple_arena/fieldbench/tuning.py` and
`pinneapple_neural/auto_surrogate.py`, which made the repository's pre-push gate fail. Branch head is now
`bf13d36fd`.

Same command, same environment:

```
173 passed, 5 skipped in 17.99s
```

Zero failures — the `lpm_shift_wing` failure above is gone, which confirms it came from the branch's stale base and not
from anything the PR does. The five skips are still the declared optional backends.
