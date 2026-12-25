# Dimensionless Duffing dataset contract

The pre-existing Arena `duffing_oscillator` entry declared t→(x,v),
timeseries mode, empty dataset parameters and 1000 training points, but the
built-in dataset registry had **no loader** for the identifier. There were no
old native labels, generating equation, operating parameters or published
split to reproduce. The Arena configuration is untouched.

This adds a new dimensionless, conservative, single-well classroom ODE
x''+αx+βx³=0 with positive α, nonnegative β and bounded initial values.
No external drive, damping, application-specific parameters, device or
operational interpretation. Actual NumPy RK4, substeps for coarse output
cadences, finite-input checks and explicit half-open [0,T) time convention.
Default 2000 points at Δt=.01, T=20, α=1, β=.5, x(0)=.7, v(0)=0. The returned
fields are t,x,v,X, conforming to the existing declared Arena schema.

```bash
python benchmarks/industrial/duffing_dataset_contract/run.py --out out/duffing
python -m unittest discover -s tests -p test_adjacent182_duffing_dataset.py
```

Sixteen predetermined parameter/IC combinations, each actual at Δt=.02,
.01,.005 (48 numerical integrations). Separately integrated DOP853 references
on the exact requested grid and mathematical Hamiltonian conservation checks.
The independent β=0 analytic harmonic limit is also exercised. All original
state, time, reference and energy arrays are retained. Actual max relative
state L2 5.33084e-8 → 3.27684e-9 → 2.02580e-10; maximum relative energy drift
4.86363e-9 → 2.14169e-10 → 1.05779e-11; minimum observed fine order 3.90489.
Harmonic relative L2 1.86419e-9. Three public registry tests passed.

VeriPhysics 50 passed, 0 failed, 2 not run; REVIEW. No model fit, no train/test
generalization claim, no physical validation, no empirical data, no geometry.
The pre-existing time-series Arena protocol is not relabeled as independent
trajectory holdout. Actual numerical dataset verification only.
