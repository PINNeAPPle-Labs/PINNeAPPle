# WindsorML evidence reconciliation

This audit reconciles the existing scalar-drag artifact for `external_benchmark:windsorml` with the independent FluidsBench field benchmark. It does not add training, new data, or an official benchmark submission.

## Source and scope

- Original civil road-vehicle dataset: [WindsorML](https://huggingface.co/datasets/neashton/windsorml), CC BY-SA 4.0, [DOI](https://doi.org/10.57967/hf/7644), [paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/42a59a5f35b1b3c3fd648397c88a7164-Abstract-Datasets_and_Benchmarks_Track.html).
- [Author v2 protocol](https://caemldatasets.org/windsorml/) documents 344 eligible cases and eight regimes; 350 complete run folders exist for 355 designed bodies. The prior scalar work pinned source revision `ba7e66955650b2ff0482517f256d84c1eda815e7` with checksums in its runner. It covers three v2 regimes only.
- The [FluidsBench WindsorML guide](https://fluidsbench.org/datasets/windsorml/) is open. At upstream revision `052c2a959df093ada80a1a0deb46701ae1a43a4a`, the [submission specification](https://github.com/FluidsBench/fluidsbench-submission/blob/052c2a959df093ada80a1a0deb46701ae1a43a4a/benchmark-specs/windsorml/submission-spec.json) records dataset version `windsorml-native-v2`, status `official`, evaluator string `windsorml-evaluator-v0.1-candidate`. The eight split identifiers and test counts are full 35, medium 35, scarce 35, super_scarce 35, geometry 71, high_drag 70, low_drag 67, image_wake 71. The identifier `default` in the existing PINNeAPPle preset is a legacy catalog label, not one of the eight upstream identifiers. The evaluator string is recorded literally, not inferred to be a finalized evaluator deployment.
- Public CFD field truth and required complete spatial support were not downloaded or scored in this audit. No field data, model result, experimental validation, CFD rerun, or industrial qualification is implied.

## Existing scalar artifact, retained unchanged

The original [model card](../../benchmarks/industrial/windsorml_drag/MODEL_CARD.md), [runner](../../benchmarks/industrial/windsorml_drag/run.py), [metrics](../../benchmarks/industrial/windsorml_drag/evidence/metrics.json), [checkpoint](../../benchmarks/industrial/windsorml_drag/evidence/models.npz), [predictions](../../benchmarks/industrial/windsorml_drag/evidence/predictions.csv), and [comparison plot](../../benchmarks/industrial/windsorml_drag/evidence/comparison.svg) were verified present in repository base `185de2db185a8be2c2c30449dddc229ec28eb595`. Original evidence records the checkpoint SHA-256 `f0499027476cbf0f0996ad46d2d1b1d694ea2ef931c30bc982aeca93495b0597` and exact checkpoint reload parity. This audit did not rerun the benchmark or rehash the checkpoint locally.

The artifact consists of deterministic NumPy/SciPy mean, ridge and RBF kernel regressors (three families × three regimes, nine fits). It is not a neural network, not an 80-epoch training campaign, and not a new validation split. Features are seven geometry-table scalars; target is source dimensionless Cd. Original training standardization and mean use train only; hyperparameter selection uses validation, and held-out test is separate. The high-drag regime is source-defined by the target and is an extrapolation stress test, not a deployment population.

| Source v2 regime | Train / validation / test | Train-mean RMSE | Ridge RMSE | RBF RMSE | RBF relative L2 | RBF signed bias |
|---|---:|---:|---:|---:|---:|---:|
| full | 276 / 33 / 35 | 0.03419 | 0.02733 | 0.02723 | 0.08945 | +0.00985 |
| geometry | 239 / 34 / 71 | 0.04510 | 0.03719 | 0.03599 | 0.11061 | -0.00778 |
| high_drag | 239 / 35 / 70 | 0.07234 | 0.06576 | 0.06437 | 0.17767 | -0.05073 |

All three RBF models fail the original local 0.05 relative-L2 gate. Each records finite and nonnegative predictions, passed; scalar accuracy, failed; field conservation, not run. Do not interpret this as VeriPhysics approval, official field score, or certified engineering performance. No fresh fitting or tuning after the original held-out results. The existing artifact's CC BY-SA attribution is retained; no additional derivatives or external files are redistributed by this reconciliation.

**Catalog classification:** existing auxiliary scalar evidence, REJECT by the recorded local accuracy gate; official field evaluation NOT RUN; no new model or dataset. Maintain the original code, checkpoint, source checksums, and evidence links rather than duplicating those assets.
