# Abstract dimensionless stochastic oscillator: disjoint trajectory study

The original preset and generator remain unchanged. This companion implements the same fixed two-dimensional linear Gaussian mathematical process, first-component noisy observation, initial state, coefficient values, dt and legacy horizons. It derives the exact transition from closed-form matrix exponential and stationary covariance, independently checks against covariance quadrature and original Van Loan transition, compares semigroup composition on 1/2/4/8/16 subdivisions and independently samples first/second moments. No operational, device or physical interpretation.

```
python -m examples.near_random_forecasting.stochastic_oscillator_reference --out results/oscillator_disjoint --generate-only
python -m examples.near_random_forecasting.stochastic_oscillator_reference --out results/oscillator_disjoint --fit-existing
```

20 independent stochastic mathematical paths, 12/4/4 fixed groups; noisy first-component 32-sample causal history predicts seven future horizons. Train-only observation-noise scale deliberately distinguishes this from legacy whole-path standard deviation. Fixed 80-epoch MLP; train-only scaler/mean/ridge and persistence. Known-law conditional Gaussian expectation uses documented initial state and observations up to origin, no hidden-state observations, no locked fit. Independent dense Gaussian covariance verifies conditional means. Dev-only marginal empirical interval radii lack formal independent calibration guarantees due overlapping windows and only four independent calibration trajectories. Callable VeriPhysics checks are not physical validation. Native states and observations, model, predictions, origin metadata, plot, report and hashes preserved. No artificial geometry.
