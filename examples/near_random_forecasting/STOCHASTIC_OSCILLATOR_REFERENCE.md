# Abstract dimensionless stochastic oscillator: disjoint trajectory study

The original preset and generator remain unchanged. This companion implements the same fixed two-dimensional linear Gaussian mathematical process, first-component noisy observation, initial state, coefficient values, dt and legacy horizons. It derives the exact transition from closed-form matrix exponential and stationary covariance, independently checks against covariance quadrature and original Van Loan transition, compares semigroup composition on 1/2/4/8/16 subdivisions and independently samples first/second moments. No operational, device or physical interpretation.

```
python -m examples.near_random_forecasting.stochastic_oscillator_reference --out results/oscillator_disjoint --generate-only
python -m examples.near_random_forecasting.stochastic_oscillator_reference --out results/oscillator_disjoint --fit-existing
```

20 independent stochastic mathematical paths, 12/4/4 fixed groups; noisy first-component 32-sample causal history predicts seven future horizons. Train-only observation-noise scale deliberately distinguishes this from legacy whole-path standard deviation. Fixed 80-epoch MLP; train-only scaler/mean/ridge and persistence. Known-law conditional Gaussian expectation uses documented initial state and observations up to origin, no hidden-state observations, no locked fit. Independent dense Gaussian covariance verifies conditional means. Dev-only marginal empirical interval radii lack formal independent calibration guarantees due overlapping windows and only four independent calibration trajectories. Callable VeriPhysics checks are not physical validation. Native states and observations, model, predictions, origin metadata, plot, report and hashes preserved. No artificial geometry.


## Actual fixed campaign

- Independent exact covariance quadrature agreement across 1/2/4/8/16 subdivisions, max absolute error 1.191e-16; transition semigroup max discrepancy 1.307e-15. Exact method is subdivision-invariant to roundoff, not an approximate integrator claiming asymptotic refinement. 100,000 independent exact draws: maximum mean error 1.366e-4, covariance error 5.804e-5. Dense Gaussian conditional mean verified independently.
- 20 genuine mathematical trajectories, 512 samples, 12/4/4 disjoint groups; 2,508/836/836 causal windows. 6,727 parameters, fixed 80 epochs, .4816s measured CPU fit.
- **REJECT**: model beats persistence and train mean at all horizons but loses known-law and ridge at every horizon. At horizon 1 model .108694, known-law .102126, ridge .102310; horizon 64 model .525688, known-law .504467, ridge .501613. No locked tuning.
- Empirical locked interval coverage 87.80–92.58%; VeriPhysics callable 6 PASS, 4 NOT RUN, coverage .6, no physical approval.
- 17 combined tests passed, Ruff clean on three new Python files. Dataset SHA256 `2abac0ad9bfcdee226706a3300322e23821ab3c4e2127074740dfa2dd5fda624`; checkpoint SHA256 `5569ad084c5c810c6680a2b05290b1d16319e461952b74e33a81d7ad40dc2c11`.
