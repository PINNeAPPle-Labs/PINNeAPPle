# Uncertainty and sensitivity studies on any model

Two questions every surrogate (or solver) raises before anyone uses its numbers: *how far can I trust this
prediction?* and *which parameters actually control it?* PINNeAPPle answers both on any model that maps an
`(n, d)` array of inputs to `(n, m)` outputs: a `pp.zoo` model, an ONNX graph, a solver wrapper or a closed form.

```python
import pinneapple as pp
from pinneapple_analysis.study_models import StudyModel

model = StudyModel.from_zoo("heatsink_forced_mlp", outputs=["r_base_k_w"])   # also from_onnx(bytes), builtin("ishigami")
X_cal, y_cal = model.reference("cal")                                         # the model's own calibration split
X_test, y_test = model.reference("test")                                      # held out: never used to calibrate

study = pp.conformal_study(y_cal[:, 0], model.predict(X_cal)[:, 0], y_test[:, 0], model.predict(X_test)[:, 0],
                           alpha=0.1, scale_cal=model.predict(X_cal)[:, 0], scale_test=model.predict(X_test)[:, 0])
print(study.coverage, study.coverage_ci)            # measured on the 900 test designs, with its Wilson interval
```

## Uncertainty (`pp.uncertainty`)

| Question | API |
|---|---|
| Interval with a coverage guarantee, measured on held-out data | `conformal_study(y_cal, pred_cal, y_test, pred_test, alpha, scale_cal=, scale_test=, group_by=)` |
| Uncertain inputs with distributions | `distributions.as_space([...])`: uniform, normal, truncnormal, lognormal (median, gsd), triangular |
| Propagate them through the model | `propagate_space(fn, space, n, method="mc" / "lhs" / "sobol", limits=)` (`pp.propagate_uncertainty`) |
| Cheap moments and Sobol indices for a smooth model with few inputs | `polynomial_chaos(fn, space, degree)` with its leave-one-out Q2 |
| Is this input inside the data the model learned from? | `ApplicabilityDomain.fit(X_ref, names, bounds).assess(X)`: inside / sparse / outside |
| Which cases need the high-fidelity solver? | `route_cases(status, pred, lower, upper, tolerance=, limits=)` + `routing_summary` |

Conformal intervals are valid on average over data like the calibration data. Two reports keep that honest: the
**reliability** list (measured coverage at several nominal levels) and the **per-group coverage** (`group_by=` an
input or the prediction), which shows where a constant-width interval under-covers. Normalised scores (a scale per
point: the prediction itself for a relative error, an ensemble spread) make the width follow the error.

The applicability gate uses the declared validity range (a model card's) and the k-nearest-neighbour distance in
standardised inputs: a point is **sparse** when its 5th neighbour is farther than for 99 % of the reference points
themselves (a hole in the data inside the range). The routing rule sends a case to the high-fidelity solver when it
is outside or sparse, when its interval is wider than the tolerance the decision needs, or when its interval
contains a decision limit.

## Scoring sample-based joint predictions

Use the empirical energy score when a model returns candidate solutions rather than only a mean and
standard deviation. Each draw contains all fields of one case; the distance is joint, not an average of
independent marginal scores. Lower is better.

```python
import numpy as np
from pinneapple_analysis.uncertainty.posterior_metrics import energy_score

draws = np.array([[[1., 2.]], [[3., 4.]]])  # (draws, cases, fields)
observed = np.array([[2., 3.]])
result = energy_score(draws, observed, field_scale=[1., 2.])
print(result["per_case"], result["mean"])
```

With scalar forecasts and `p=1`, this is the empirical ensemble CRPS. For joint forecasts the default
uses Euclidean distance; `p` is the distance exponent, strictly between zero and two. Use fixed, positive
field scales chosen independently of the evaluation set when fields have different units, and keep them
the same across competing forecasts. The score treats the draws as an equally weighted empirical
distribution (including self pairs), not an unbiased estimator for the distribution behind a finite ensemble.
Joint scoring has quadratic cost in the number of draws, with blockwise pair distances to bound memory.
It is a standalone score, not an acceptance gate or a replacement for the Gaussian metrics below.

## One framework for all of it (`pp.uncertainty.UQFramework`)

The pieces above answer one question each. A surrogate in service needs them together, for the same prediction, and
it needs the verdict that follows to be a measured statement. `UQFramework` composes them for any model -- a PINN, a
neural operator (fields keep their trailing axes, so `(cases, points)` scores like `(cases,)`), a `pp.zoo` model, a
POD-GP, an ONNX graph or a NumPy callable:

```python
import numpy as np
from pinneapple_analysis.uncertainty import UQAcceptance, UQFramework

fw = UQFramework.fit(members=[m1, m2, m3], method="ensemble",       # or "mc_dropout", "conformal", "gp",
                     X_cal=X_val, y_cal=y_val,                     # "laplace", "residual", "aleatoric"
                     X_ref=X_train, level=0.9)                     # X_ref fits the applicability domain;
                                                                   # X_cal is never the training split
out = fw.predict(X_new)                 # value, std, lower, upper, in_domain, status
report = fw.assess(X_test, y_test, acceptance=UQAcceptance(min_coverage=0.85, max_mean_width=0.5))
print(report.render())                  # coverage + bound, ECE, cost, domain gate, verdict and its reasons
report.to_dict()                        # the record VeriPhysics reads
```

| What it measures | Where it comes from |
|---|---|
| Coverage at the level, per element and per case, with its exact binomial lower bound | `report.coverage`, `report.verdict["coverage_bound"]` |
| Coverage across a curve of levels (the interval's reliability) | `report.by_level` |
| ECE, PIT statistics, Gaussian NLL, sharpness | `report.calibration` |
| Whether the width tracks the error | `report.reliability["error_width_rank_correlation"]`, `width_to_error` |
| The domain gate: share inside / sparse / outside, and recall and AUROC against labelled outside cases | `report.ood` (`ood_labels=` in `assess`) |
| Cost: model calls counted by a forward hook, case evaluations, ms per case | `report.cost` |
| The verdict, with the criteria it was decided against | `report.verdict` |

Two of the methods need nothing but the trained model and a calibration split -- no retraining, no extra members:

| Method | What it is | Extra arguments |
|---|---|---|
| `method="laplace"` | A post-hoc Laplace posterior over the trained weights, delta-method predictive variance `g(x)ᵀ Σ g(x)`. `scope="last_layer"` is the exact last-layer Bayesian answer (one forward pass per calibration point and one small inverse); `scope="all"` is a diagonal Fisher (one backward per calibration point to fit, one per test point to predict). | `scope=`, `prior_precision=` (or `select_prior_precision`), `output_scale=` |
| `method="residual"` | The model's own PDE residual as the *local* scale, calibrated conformally: `I(x) = f(x) ± q·(|r(x)| + floor)`. The only method here that is local without being built from weight spread. | `residual_fn=` (`X -> residual`), `alpha=`, `floor_ratio=` |

`output_scale=` is the one argument that matters for a physics-constrained model. A hard-constrained ansatz
`u(x) = a(x)·net(x) + c(x)` has Jacobian `a(x)·φ(x)` with respect to the last layer, so folding `a` into the design
makes the width vanish exactly where the constraint pins the output -- and reporting a full-width interval on a value
the model reproduces by construction is the failure mode this argument removes. The measured comparison of every
method under a hard and a soft constraint -- coverage, calibration, cost and boundary violations -- is in
[UQ under constraints](../dev/UQ_RESTRICOES.md).

**The verdict is the point.** It accepts only when the *lower confidence bound* of the measured coverage reaches the
required level (0.9 of 200 cases is not evidence of 0.9 coverage), and then only when the criteria the caller stated
hold: the mean interval width, the calibration error, the share of cases outside the reference domain. A criterion
the caller did not state is reported and not gated -- a number without a criterion is never a pass. The widths can be
recalibrated on the calibration split (`recalibrate_width="variance"` / `"temperature"`), which the record states, and
a conformal head carries its finite-sample guarantee only when `n` supports it.

Propagation keeps the surrogate's own error inside the margin: `fw.propagate(fn, space, limits=(-0.25, 0.25))` returns
the Monte Carlo of the inputs, the probability of meeting the limits, and the same probability once the calibrated
half-width is subtracted at every propagated sample -- which is the question a decision actually asks.

```python
from pinneapple_veriphysics.uncertainty_gate import gate_from_assessment

gate = gate_from_assessment(report, subject="drag coefficient at cruise")
gate.status, gate.approved, gate.reasons        # pass / fail, and why
case = gate.case(case, actor="analyst")         # uq.coverage / uq.width / uq.calibration / uq.domain checks,
                                                # the uncertainty evidence and the applicability facts
```

A failed `uq.coverage` check makes the validation case `failed`; a refused measurement records the uncertainty as
*not calibrated*, so the case reads `review required` and `VP-UQ-UNCALIBRATED` names the measured numbers. See
[VeriPhysics](../core_concepts/veriphysics.md) for the case, the findings and the scope of use.

### What was measured (`benchmarks/uq_framework.py`)

Three families, one acceptance criterion for all of them (bound of the coverage ≥ 0.85 at the 0.90 interval, ECE ≤
0.10, mean width narrower than twice the spread of the reference values), about two minutes on four CPU cores, record in
`benchmarks/_out/uq_framework.json`. "scaled" applies the width ×0.25 / ×1 / ×4 and shows the verdict of each
(`A`ccept / `R`eject): a decision layer that accepts an interval four times too narrow is not measuring anything.

| family | method | coverage | bound | ECE | width | calls | ms/case | verdict | scaled |
|---|---|---|---|---|---|---|---|---|---|
| pinn (burgers_1d) | ensemble | 0.477 | 0.442 | 0.133 | 0.127 | 3 | 0.03 | reject | R R A |
| pinn | mc dropout | 0.832 | 0.805 | 0.046 | 0.371 | 50 | 0.42 | reject | R R R |
| pinn | conformal | 0.912 | 0.890 | 0.097 | 0.555 | 1 | 0.01 | accept | R A R |
| pinn | ensemble + recalibrated | 0.887 | 0.863 | 0.044 | 0.467 | 3 | 0.02 | accept | R A R |
| operator (FNO2d Darcy) | ensemble | 0.000 | 0.000 | 0.125 | 7.6e-4 | 3 | 1.58 | reject | R R R |
| operator | conformal | 0.975 | 0.887 | 0.155 | 6.0e-3 | 1 | 0.87 | reject | R R R |
| operator | ensemble + recalibrated | 0.000 | 0.000 | 0.120 | 5.4e-3 | 3 | 0.80 | reject | R R R |
| surrogate (1-D heteroscedastic) | ensemble | 0.204 | 0.163 | 0.194 | 0.057 | 5 | 0.01 | reject | R R R |
| surrogate | mc dropout | 0.908 | 0.872 | 0.038 | 0.495 | 50 | 0.10 | accept | R A R |
| surrogate | conformal | 0.888 | 0.850 | 0.027 | 0.453 | 1 | 0.01 | reject | R R R |
| surrogate | aleatoric (variance head) | 0.956 | 0.928 | 0.069 | 0.528 | 1 | 0.04 | accept | R A R |
| surrogate | ensemble + recalibrated | 0.892 | 0.854 | 0.035 | 0.471 | 5 | 0.02 | accept | R A R |

What the table says, in the order it matters: an ensemble's spread is a disagreement bar and nothing more (0.48 of
the cases covered at a 0.90 level, uncalibrated); recalibrating it on the calibration split takes the same members to
0.89 and an *accept*; MC dropout is faithful in the scalar family and over-wide on the PINN; the under-trained FNO
agrees with itself and is confidently wrong, which is exactly the case the framework refuses (coverage 0.000 with a
width of 7.6e-4 -- the members are near-identical and the domain gate is the only thing that catches those cases,
AUROC 0.979); and no method is accepted at a width it was not measured at.

The numbers are reproducible with `python -m benchmarks.uq_framework`; the training budget is deliberately reduced
(the subject is the measurement, not the models' accuracy), and the operator's 100 epochs are not enough for a good
surrogate -- which is why that family is refused, not a property of the framework.

### What the framework does not claim

The coverage bound assumes independent cases, which a held-out split of designs gives; the elements of one field are
not independent, so the bound is computed per case (a case counts when every element is inside) and the element-level
coverage is reported beside it. The conformal guarantee is marginal over exchangeable cases and says nothing about a
region the calibration data do not cover -- that is what the domain gate and the per-status coverage are for. A
calibrated width bounds the error at the stated level for cases like the ones it was measured on, and for nothing
else: no number here is a safety margin until the verdict is `accept` for *this* use.

## Sensitivity (`pp.sensitivity`)

| Question | API |
|---|---|
| Share of output variance per input, with confidence intervals | `sobol_indices(fn, space, n, second_order=True)` (`pp.sobol_indices`) |
| Same, from runs done elsewhere (OpenFOAM, CalculiX, a campaign) | `saltelli_design(space, n, seed=)` → run → `sobol_from_runs(space, n, run_ids, Y, seed=)` |
| From an existing dataset, no designed experiment | `first_order_given_data(X, y)` |
| Cheap screening of many inputs | `morris(fn, space, r)`: mu*, sigma, ``r (d + 1)`` evaluations |
| Shape of each effect, interactions | `effect_curves(fn, space)`: partial dependence + ICE |
| Local gradient | `local_derivatives(fn, x0, torch_fn=)`: autodiff for torch models, central differences otherwise |
| Which inputs can be fixed? | `freeze_recommendation(indices, threshold)` and the direct check `verify_freeze(fn, space, frozen)` |

The estimators are Saltelli (2010) for first order, Jansen (1999) for total and Saltelli (2002) for second order,
with percentile-bootstrap intervals. `tests/test_sensitivity.py` checks them against the exact indices of the
Ishigami and Sobol' G functions (`pinneapple_analysis.sensitivity.testfunctions`). An input is recommended for
freezing only when the **upper** bound of its total index is below the threshold for every output; an estimate
below the threshold with a wider interval is reported as *inconclusive* (more samples needed), never as freezable.

## Apps

- [Engineering Sensitivity Lab](sensitivity_lab.md) (sensitivity.pinneapple.org): Sobol, Morris, effect curves,
  derivatives and the freeze recommendation for a model, solver runs or a dataset.
- [Engineering Uncertainty Lab](uncertainty_lab.md) (uncertainty.pinneapple.org): intervals, applicability alerts,
  the routing rule and propagation for a model and its data.
