# Lorenz-96: mathematical disjoint trajectory forecast

This independent dimensionless companion preserves the existing preset and generator. It uses the same cyclic 40-component equation, forcing, sample interval, initial perturbations, transient duration, relative observation-noise level, target channel 0 and horizons. Its native labels are DOP853 with fixed tight tolerances, not the original RK4; observations use a train-only noise scale rather than per-trajectory future information. This is a separate protocol. No operational interpretation or physical validation.

```
python -m examples.near_random_forecasting.lorenz96_reference --out results/lorenz96_disjoint --generate-only
python -m examples.near_random_forecasting.lorenz96_reference --out results/lorenz96_disjoint --fit-existing
```

20 independent trajectories, frozen 12/4/4 groups. Each 8×40 causal observation history forecasts target channel 0 at seven horizons. Fixed 80-epoch MLP, train-only feature scaling and train-only mean/ridge, persistence comparator, dev-only empirical interval radii. Overlapping windows within trajectories and only four independent calibration trajectories preclude claiming formal coverage guarantees. Locked not used for selection. Short-time independent RK4→DOP853 convergence and exact constant equilibrium/quadratic norm identity checked; not long-time pathwise convergence of chaotic dynamics. Real native states, observations, split/origins, model and baseline predictions, checkpoint, model card and plot are saved. External-model VeriPhysics callable check coverage does not imply physical validation.
