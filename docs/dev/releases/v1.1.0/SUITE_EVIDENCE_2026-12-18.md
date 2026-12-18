# Torch-enabled suite run for the surrogate and structural workflows (2026-12-18)

Evidence for #3722. The suite below ran on this machine, not in hosted CI: GitHub Actions has been unavailable since
2026-11-05 (billing), so the checks a reviewer would read from the checks tab run here and are recorded here.

## Environment

| | |
|---|---|
| commit | `a93d2edd9ae84ee261d0d4012803e6e4af6f98b0` (`src/` and `tests/` identical to the released `a0d6ed51b`; the only later commit touches `docs/`) |
| machine | macOS, Apple silicon (arm64) |
| Python | 3.11.16 |
| torch | 2.16.0 |
| numpy | 2.4.6 |
| optuna | 5.1.0 |
| pytest | 9.2.0 |
| PINNeAPPle | 1.1.0 (`pinneapple.__version__`) |

The interpreter was a clean virtualenv created from the published `pinneapple[mcp]==1.1.0` wheel, with `pytest` and
`optuna` added. The checkout's `conftest.py` puts `src/` on `sys.path`, so the tests exercised the checkout, not the
installed copy.

## Command

```bash
python -m pytest -o addopts="" -q -p no:cacheprovider --junitxml=suite-main.xml \
  tests/test_arena_nas.py tests/test_artifact_registry.py tests/test_auto_surrogate.py \
  tests/test_case_surrogate_pipeline.py tests/test_data_registry.py tests/test_fieldbench.py \
  tests/test_fieldbench_experiment.py tests/test_fieldbench_geometry.py tests/test_fieldbench_memory.py \
  tests/test_fieldbench_open_dataset.py tests/test_fieldbench_operators.py tests/test_fieldbench_presets.py \
  tests/test_fieldbench_tabular.py tests/test_fieldbench_vtk.py tests/test_physics_data_registry.py \
  tests/test_structural_integration.py tests/test_surrogate_campaign.py tests/test_surrogate_campaign_training.py
```

`-o addopts=""` is needed because the project's `addopts = "-q"` plus a command-line `-q` becomes `-qq`, which drops
the final count line.

## Result

```
1 failed, 161 passed, 5 skipped in 16.45s
```

167 collected. The five skips are declared, not silent: `onnx` (export extra) absent, `physicsnemo` absent twice, and
`tests/test_fieldbench_tabular.py` (`pytest.importorskip("sklearn")`) and `tests/test_fieldbench_vtk.py`
(`pytest.importorskip("pyvista")`) skipped at collection.

## The one failure: a bundled model card does not match its manifest

```
FAILED tests/test_data_registry.py::test_both_sources_are_in_one_list_with_a_licence_and_a_citation
AssertionError: lpm_shift_wing   # Entry(...).licence == ""
```

Root cause, reproduced without the test:

```
$ python -c "from pinneapple_hub.zoo import info; info('lpm_shift_wing', offline=True)"
ChecksumMismatchError: bundled model_card.json of 'lpm_shift_wing': SHA-256
1b9a510daa829e59a4a96c789cc3c9d5edcec6643dbcbc8c366c670760c0fac0 does not match the manifest
(9d6bbccb9b30f9392808c6df895737f72e97f60207fb4efac6a58201fa80d8e9)
```

The working-tree file is clean and `git cat-file -p HEAD:<path>` hashes to the same `1b9a510d…`, so the mismatch is in
the committed tree: `src/pinneapple_hub/zoo/manifest.json` carries `9d6bbccb…` for
`models/lpm_shift_wing/model_card.json`. `pinneapple_data.registry._model_card` catches every exception from
`pinneapple_hub.zoo.info` and returns blank strings, so the registry entry loses its licence instead of surfacing the
checksum error. Anything else that loads that card offline fails the same way.

This is a content defect in the 1.1.0 tree, not a property of this environment.

**Status (2026-12-18):** reconciled. The card's prose was rewritten in `787d68145` without the manifest being updated;
the manifest entry now carries the size and SHA-256 of the shipped bytes (`1b9a510d…`, 10290), and a sweep of all 62
zoo files finds no other divergence. The record above is left as it was measured.

## Re-run after the fix

Same command, same environment, on `07d61c34f`:

```
162 passed, 5 skipped in 21.74s
```

No failures. The five skips are the same optional-backend ones listed above.

## What this run does not cover

- No GPU smoke (`mps`/`cuda`); CPU only.
- No Linux or Windows run; this was macOS/arm64.
- Not the full suite: only the surrogate campaign, structural integration, Arena NAS, FieldBench and registry files.
- No benchmark accuracy claim: these are regressions, not measurements.
