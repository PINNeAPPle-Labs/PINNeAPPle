# WindsorML: scalar drag benchmark (experimental)

**Scope.** Independent tabular baseline on the original [WindsorML](https://arxiv.org/abs/2407.19320) automotive WMLES coefficient data. This is not a rerun of the authors' CFD, experimental validation, or a surface/volume surrogate. PINNeAPPle VeriPhysics supplies relative L2 and check records. The regressors are explicit NumPy/SciPy implementations, not neural networks.

## Inputs, splits and fitting

Inputs are the seven named columns in the source geometry table: three dimensionless shape ratios, side taper, clearance, bottom taper angle and frontal area. Supply the native numeric values from the pinned table without unit conversion: do not substitute SI quantities for a source-native angle or clearance value without checking the upstream CAD convention. The scalar output is the authors' dimensionless drag coefficient Cd (not force). No flow fields, run IDs, labels from validation/test, or field-derived statistics enter the features. The source split named high_drag is explicitly target-defined by the publisher and is therefore a deliberately selected extrapolation stress test, not a prospective deployment population.

Three families per official v2 regime: constant training mean; ridge on seven train-standardized inputs with unpenalized mean; Gaussian RBF kernel ridge with train-standardized centers and a training-target mean. Fit only on the training set; select alpha (and gamma for RBF) by minimum validation RMSE using the grids in run.py. All fitting is deterministic, with no random initializations and no refit on validation data. Full uses 276/33/35 cases, Geometry 239/34/71, High-drag 239/35/70. The code verifies disjoint IDs, expected counts and exclusion of duplicates/unavailable runs in every protocol. The regimes overlap by design and are not pooled.

## Held-out results (dimensionless Cd)

| Official v2 regime | Mean RMSE | Ridge RMSE | RBF RMSE | RBF signed bias | RBF relative L2 |
|---|---:|---:|---:|---:|---:|
| Full | 0.03419 | 0.02733 | 0.02723 | +0.00985 | 8.95% |
| Geometry | 0.04510 | 0.03719 | 0.03599 | -0.00778 | 11.06% |
| High-drag | 0.07234 | 0.06576 | 0.06437 | -0.05073 | 17.77% |

The RBF improves over the mean in all subsets but **fails the local 5% relative L2 gate in all three**. This tolerance is a benchmark decision, not a paper claim or an engineering standard. It also systematically underestimates selected high-drag cases. Predictions were finite and nonnegative, but a scalar has no field conservation or PDE residual to verify. Do not use it to certify a vehicle or a drag-reduction design. The harder baseline to beat next is the linear ridge, not the constant mean.

## Reproduce and load

From the repo root with PINNeAPPle available, or with that root in PYTHONPATH (verified with Python 3.12, NumPy 2.3.5, SciPy 1.17, Matplotlib 3.10):
```sh
mkdir -p /tmp/windsorml-input
src=https://huggingface.co/datasets/neashton/windsorml/resolve/ba7e66955650b2ff0482517f256d84c1eda815e7
for p in geo_parameters_all.csv force_mom_all.csv splits/v2/manifest.json; do
  curl -fsSL "$src/$p" -o "/tmp/windsorml-input/${p##*/}"
done
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python benchmarks/industrial/windsorml_drag/run.py \
  --data /tmp/windsorml-input --out /tmp/windsorml-evidence
PYTHONPATH="$PWD:benchmarks/industrial/windsorml_drag" python -m unittest discover \
  -s benchmarks/industrial/windsorml_drag -p 'test_*.py'
```

[Checkpoint](evidence/models.npz) SHA-256: `f0499027476cbf0f0996ad46d2d1b1d694ea2ef931c30bc982aeca93495b0597`. One archive holds all nine experiment artifacts. Load with NumPy `allow_pickle=False`, take keys prefixed with, for example, `geometry__rbf__`, remove that prefix, and pass the resulting dictionary and input array to `run.predict`. Only numeric and fixed-width string arrays are stored. Reloaded coefficients gave exactly identical held-out predictions in the execution environment.

[Complete scores](evidence/metrics.json) · [Observed vs predicted](evidence/comparison.svg) · [Held-out RBF predictions](evidence/predictions.csv).

## Attribution

Original CFD, geometry data and official split protocol: Ashton et al., [WindsorML](https://proceedings.neurips.cc/paper_files/paper/2024/hash/42a59a5f35b1b3c3fd648397c88a7164-Abstract-Datasets_and_Benchmarks_Track.html), [dataset DOI](https://doi.org/10.57967/hf/7644), [v2 split specification](https://caemldatasets.org/windsorml/). Source tables are downloaded separately. The data-derived outputs in evidence/ are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) with that attribution; they contain analysis/transformations, not the original CFD fields.
