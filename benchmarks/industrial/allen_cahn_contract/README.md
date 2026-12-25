# Allen–Cahn 1D numerical protocol audit

Dimensionless mathematical benchmark, distinct from the 2D primary PDE.
This audit retains separate original protocols:

* `AllenCahn1DTask` and discrete-time PINN: fixed Dirichlet -1, reaction coefficient 5.
* Dataset loader and dataset-backed arena: periodic grid, coefficient 5.
  The arena residual previously used coefficient 1; this patch aligns it with
  the actual loader without changing the independent standalone tanh example.
* Cross-framework: Fourier/ETDRK4 periodic reference, but fixed -1 boundary
  samples as documented by the legacy protocol. The mismatch is measured,
  not treated as exact periodic or Dirichlet consistency.

The task RK4 reference now steps exactly to each requested output time rather
than labeling floor-strided time samples with linspace, and rejects out-of-range
or nonfinite solutions instead of silently clipping them. No API/BC/IC changes.

Run from repo root:
```bash
python benchmarks/industrial/allen_cahn_contract/run.py --out out/allen_cahn
pytest -q tests/test_adjacent156_allen_cahn.py
```

10 predetermined epsilon values, paired periodic and fixed Dirichlet variants:
20 actual configurations, each FD 64/128/256 and spectral 512 intervals, DOP853.
Store full mathematical x/t/field arrays. No manufactured CAD, no new neural
model: this is reference/protocol validation, not a new model leaderboard.
Verification screens are fixed in the script; four nonmonotone mesh comparisons
and the periodic-vs-fixed boundary mismatch remain failed. Max relative field
error over sweep 0.00300237, 0.00178458, 0.000493318; this aggregate trend does not
erase individual failures. Discrete energy growth and FD overshoot zero.
Nonuniform requested output cadence RK4 independent error 6.01e-12; dataset
Radau vs independent DOP853 3.76e-7; Fourier ETDRK4 vs DOP853 same spectral
grid 5.27e-10. Periodic seam mismatch 0.00273125 against fixed -1.
VeriPhysics recorded 79 passed, 5 failed, 1 not run: REJECT for the combined
protocol audit, not a physical validation. No model or empirical claims.
