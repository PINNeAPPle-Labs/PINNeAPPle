# Lorenz-96: mathematical disjoint trajectory forecast

This independent dimensionless companion preserves the existing preset and generator. It uses the same cyclic 40-component equation, forcing, sample interval, initial perturbations, transient duration, relative observation-noise level, target channel 0 and horizons. Its native labels are DOP853 with fixed tight tolerances, not the original RK4; observations use a train-only noise scale rather than per-trajectory future information. This is a separate protocol. No operational interpretation or physical validation.

```
python -m examples.near_random_forecasting.lorenz96_reference --out results/lorenz96_disjoint --generate-only
python -m examples.near_random_forecasting.lorenz96_reference --out results/lorenz96_disjoint --fit-existing
```

20 independent trajectories, frozen 12/4/4 groups. Each 8×40 causal observation history forecasts target channel 0 at seven horizons. Fixed 80-epoch MLP, train-only feature scaling and train-only mean/ridge, persistence comparator, dev-only empirical interval radii. Overlapping windows within trajectories and only four independent calibration trajectories preclude claiming formal coverage guarantees. Locked not used for selection. Short-time independent RK4→DOP853 convergence and exact constant equilibrium/quadratic norm identity checked; not long-time pathwise convergence of chaotic dynamics. Real native states, observations, split/origins, model and baseline predictions, checkpoint, model card and plot are saved. External-model VeriPhysics callable check coverage does not imply physical validation.


## Fixed campaign measured results

- RK4 short-time relative L2 versus DOP853: 0.0368003, 0.00285494, 0.000193753, 0.0000126218 at 1, 2, 4, 8 substeps. Maximum quadratic identity residual 1.365e-12, exact constant equilibrium reproduced. No long-time pathwise accuracy claim.
- 20 independent 512-sample trajectories; 2,652/884/884 windows from 12/4/4 separate groups. 25,159 parameter MLP, 80 epochs, 0.729 s measured CPU fitting.
- **REJECT**: ridge beats the neural model at every locked horizon. At horizon 1, RMSE model 1.3998, persistence 1.0865, ridge 0.8079; at horizon 64 model 4.7362, mean 3.7775, persistence 5.3403, ridge 3.9292. Long-horizon errors no better than train mean. No locked tuning or selection.
- Dev-only empirical interval coverage on locked observations: 89.59–91.40%. External-model VeriPhysics: 6 PASS, 4 NOT RUN, coverage 0.6. No physical verification or approval.
- Dataset SHA256 `3776483fd1f26311ec784d4a1a8dfaefbb5aeb010062068d49a991e59729e3e6`; checkpoint SHA256 `501dab6b3e6099b4033276966f9feb60f349b519a75f2a19d56be72b72b818ad`.
