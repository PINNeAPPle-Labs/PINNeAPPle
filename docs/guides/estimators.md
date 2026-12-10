# The estimator stack: classical and tabular models beside the neural ones

The library's neural half trains on fields. A thermal table of two hundred rows does not, and neither does a
response surface or a gradient-boosted model of four crash quantities. `pinneapple_estimators` is the contract those
models satisfy, so that a caller can treat them the same way whatever is underneath.

```python
import numpy as np
from pinneapple_estimators import TabularEstimator, describe

est = (TabularEstimator("hist", seed=7, feature_names=("W", "L", "u"),
                        target_names=("Rth", "dP"), target_transform=("identity", "log"),
                        target_units={"Rth": "K/W", "dP": "pressure"})
       .fit(design, targets))
print(describe(est))
price = est.predict(new_designs)            # (n, 2) in physical units
est.save("thermal_model")                   # one directory: estimator.json + state.pkl
back = TabularEstimator.load("thermal_model")
```

## What the contract is

| Member | What it promises |
|---|---|
| `fit(X, y)` | returns `self`, so construction and training read as one expression |
| `predict(X)` | always `(n_samples, n_outputs)`, in physical units, even for one target |
| `save(path)` / `load(path)` | a directory holding `state.pkl` and a JSON `estimator.json`; loading without the manifest is refused |
| `capabilities` | declared, not discovered: differentiable, multi-output, uncertainty, categorical, incremental |
| `metadata` | feature and target names, their units, the seed, the protocol version |

`check_estimator(est, X, y)` runs the compatibility suite a new adapter has to pass: shape stability, `fit` returning
self, `predict` before `fit` raising `RuntimeError`, a save/load round trip that reproduces the predictions, and
metadata that describes the shapes that actually came back.

`EstimatorRegistry` maps a name to a constructor, with the module it needs. `create("xgboost")` on a machine without
XGBoost raises a sentence naming the extra (`pip install pinneapple[ml]`) and listing the families that do work;
`constructible()` lists those.

## The families

| Name | Backend | Notes |
|---|---|---|
| `hist` | scikit-learn histogram gradient boosting | no optional dependency; the default |
| `ridge`, `random_forest`, `gaussian_process` | scikit-learn | the Gaussian process carries a predictive standard deviation |
| `xgboost`, `lightgbm`, `catboost` | optional, `pinneapple[ml]` | |
| `sklearn` | any scikit-learn regressor | one copy per target when the backend is single-output |
| `torch` | any `nn.Module` | `fit_fn`/`predict_fn` supplied by the caller; `predict_tensor` is the differentiable door |

`TabularEstimator` adds what an engineering table needs and a mesh does not:

* **one independently fitted model per target**, recorded as `metadata.notes["output_mode"]`;
* **categorical columns** encoded once at `fit` and reused; a value never seen becomes `-1` ("unknown"), not an
  exception and not a silent zero;
* **missing values** imputed from statistics fitted on the training rows;
* **`target_transform`** — `"log"` or `"log10"` for a positive quantity spanning decades (a pressure drop over a 20:1
  range of hydraulic diameters). The transform is recorded in the manifest and `predict` still returns physical units.

## Units and nondimensional groups

`FeaturePipeline` takes declared columns (name, unit, transform) and converts to SI, keeping a provenance list with the
factor of every column:

```python
from pinneapple_estimators import ColumnSpec, FeaturePipeline

pipeline = FeaturePipeline([ColumnSpec("mdot", "kg/h", "log"), ColumnSpec("Tin", "degC", "standardize")])
pipeline.fit(rows)
matrix = pipeline.transform(rows)          # kg/s, K, then the transforms
pipeline.provenance()                      # [{'column': 'mdot', 'to_si_factor': 0.000278, ...}, ...]
```

`nondimensional(group, quantities)` computes Re, Pr, Nu, Bi, Pe, Gr, Ra and Ma as monomials over named inputs and
**proves the result is dimensionless**: every exponent is applied to the dimension vector of that input's unit, and a
group whose result is not dimensionless raises `DimensionalError` naming the symbol. A Reynolds number built from a
diameter in mm and a viscosity in cP does not silently come out a thousand times wrong; it does not come out.

```python
from pinneapple_estimators import nondimensional

nondimensional("Re", {"rho": (998, "kg/m^3"), "v": (2.0, "m/s"), "L": (50, "mm"), "mu": (1.0, "cP")})
# {'group': 'Re', 'value': 99800.0, 'dimension': (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 'steps': [...]}
```

## The gates, and the fourth answer

`pinneapple_veriphysics.tabular_gates.run_tabular_gates` asks five questions and answers each with one of **passed**,
**failed**, **inconclusive** or **unsupported**:

| Gate | What it asks | When it cannot answer |
|---|---|---|
| `held_out_error` | relative L2 over rows the model never saw | no held-out rows → *inconclusive* |
| `physical_bounds` | every prediction against the hard limits of its quantity (`pinneapple_data.physical_units`) | no target names a known quantity → *inconclusive* |
| `conservation` | the imbalance of a conserved observable the caller supplies | no callable → *unsupported* |
| `domain_of_validity` | the share of rows outside the training envelope | no envelope → *inconclusive* |
| `pde_residual` | — | always *unsupported*: a tabular model has no field for a numerical operator |

`report.ok` is true only when every gate ran and passed. An undecided gate is not a pass, which is the whole reason
there are four states instead of a boolean. `to_dict()` is the machine-readable evidence, and `record(ledger, ...)`
seals every gate — including the ones that did not decide — into an `EvidenceLedger`.

A fitted model with a passing gate report is still a *candidate*: whether it may be used for a decision is an
engineer's call, and that is `pinneapple_data.review`.

## Leak checks

`leakage_check(X, y, train_index=..., time=..., train_times=...)` reports the four ways a table leaks: a constant
column (warning), a feature that is a target under another name or an affine function of one (error), a held-out row
that repeats a training row (error), and overlapping time windows between the halves (error). The findings are
returned, never raised, because a reviewer needs all of them at once.

## The worked example

`examples/estimator_thermal_surrogate` is the whole stack on a plate-fin heat sink: seven design variables, labelled
with published correlations (Nu = 7.541 for a channel between isothermal plates, Shah & London 1978 Table 42), a
dimensionally checked Reynolds number, a `TabularEstimator` with the pressure drop fitted on its logarithm, and the
gate report. It reports two error numbers per target on purpose — the global relative L2, which the smallest channels
dominate, and the median absolute error a typical design sees — and it prints the three worst designs by name.

```bash
python examples/estimator_thermal_surrogate/run.py --rows 600
```
