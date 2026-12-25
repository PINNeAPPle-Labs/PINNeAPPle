# Arena 2D Taylor–Green numerical protocol audit

This is a dimensionless mathematical reference, not a physical equipment or
turbulence benchmark. The original `NavierStokesTGV2DTask` uses [0,2π]²,
t∈[0,1], ν=.01, unit amplitude, fixed exact values at the edges. The prior
primary preset #63/#3910 uses the same periodic vortex up to a π/2 translation
of both coordinates, with parameterized domain and ν≥.02. Its 20 native designs,
previous 80-epoch model, grouped 14/2/4 split and REJECT status are preserved.
No redundant trained model is created or evaluated here.

At the exact original parameter, this supplementary audit reuses the previously
implemented conservative discrete operators but integrates the prescribed
periodic vorticity with DOP853 instead of the previous RK4. Four genuine spatial
resolutions (8/16/32/64 per direction) produce all 21 stored vorticity, velocity,
pressure, exact comparison and energy arrays. A separate 4/8/16/32-step Euler
study compares with the exact semidiscrete mode to isolate temporal error.
This single-mode vorticity has vanishing nonlinear advection; no general
Navier–Stokes or turbulence validation is implied.

Run:
```bash
python benchmarks/industrial/tgv_arena_contract/run.py --out out/tgv_arena
pytest -q tests/test_adjacent158_tgv_contract.py
```

## Measured results
Velocity relative L2 .0514673 → .0127591 → .00318314 → .000795370;
pressure .100292 → .0253573 → .00635661 → .00159023. Finest orders
2.00075 and 1.99903. Finest divergence 1.28e-15, pressure-Poisson
relative residual 1.45e-14, kinetic energy/enstrophy growth zero.
Euler time error 4.52331e-5 → 5.63858e-6, observed order 1.00057.
Coarse velocity/pressure gates and medium pressure gate failed, retained.

The original training sampler counts/seed (4000/800/800, seed 42) and the
original evaluate() grid (4805 points) are exercised unchanged.
Analytic model-vs-label relative errors eval 6.53e-8, BC 5.17e-8,
IC 1.42e-7; fresh independent point autograd PDE squared loss 9.94e-20.
Exact coordinate tuple overlap is zero, but the original collocation and
IC share identical sampled x values because of seed reuse. This is not a
grouped held-out split or evidence of independent realizations. The fresh
seed points do not modify the legacy split. No training or model generalization
claim; previous #63 model had its own actual group holdout and REJECT.

VeriPhysics: 46 passed, 3 failed, 2 not run, REJECT for combined audit.
No changes to original API. No new neural artifact, no empirical or
engineering qualification, no fabricated CAD. Three focused tests pass.
