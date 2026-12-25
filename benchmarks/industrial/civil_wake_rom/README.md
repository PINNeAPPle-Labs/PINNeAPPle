# Fixed circular-cylinder educational LBM and grouped POD-ROM

Separate numerical study of `lab_rom:cylinder_wake` with existing D2Q9 BGK solver and fixed circular obstacle. Unlike the original single long Re=100 trajectory protocol, this is a short, low-Re, dimensionless educational reference with different independent trajectories. Original APIs and protocol unchanged/unvalidated; no aircraft, moving body, design optimization or industrial prediction. No experimental data and no OpenFOAM claim.

## Reproduce

```sh
python benchmarks/industrial/civil_wake_rom/run.py --out ./wake-results --generate-only
python benchmarks/industrial/civil_wake_rom/run.py --out ./wake-results --fit-existing
pytest -q tests/test_civil_wake_rom.py
```

Actual original LBM kernel source blob 1132f15a964f4b452d108bd398a004453ab0a3dc and original ROM experiment blob d270b81d6e3185d6e91cab715c6b4d3354c11516 at base b8cd1e32697156780673fdb3ea7ee1f04ae6495c. Native PyTorch CPU D2Q9 numerical simulations. Raw density, velocity, fixed obstacle mask, lattice coordinates, initial field, final populations and config archived. No standalone CAD or physical water-unit calibration.

## Actual independent numerical evidence

- Original-style preliminary D=10 cells/diameter pilot became nonfinite; D=12 finite. Both archived, with original failure retained. Three independent mesh resolutions D=12/16/20 cells per diameter at matched nondimensional duration; all finite, final late probe amplitude relative change 9.2741% (declared threshold 15%). Different discretized infinitesimal initial disturbances and transient windows prevent claiming phase convergence; no general mesh independence. Solver reported near stability-limit warnings.
- Ten whole native trajectories at fixed geometric domain, 6000 lattice steps and 100 snapshots each; all finite. Frozen train/dev/locked 6/2/2 group split before execution. Density/velocity snapshots and approximate macroscopic mass ledger retained. Several density-deviation and one native approximate mass-balance gate failed, so this is not physically approved. Native snapshot macroscopic flux/time integral is an approximate diagnostic, not exact population-level boundary conservation.
- Train-only SVD mean/basis and affine latent map; candidate rank 4/8/12/16 selected on dev groups only (rank 16, dev relative fluctuation error .259473). 25,596 fluid features, 16 basis columns, 16×16 affine map plus intercept. Trained basis captures 97.8467% of training variance. No neural epochs, no fabricated speedup. Locked rollout starts from one observed snapshot, forecast horizon 12 subsequent snapshots.
- Locked relative fluctuation errors .229561 and .436632 versus persistence 1.237139 and .529284. One locked accuracy failure despite both beating persistence. VeriPhysics **REJECT** 33 passed / 6 failed / 2 not run (one forecast, four native density deviations, one approximate native mass balance failed; exact open population balance and experiment not run). No locked tuning. No original nominal long-window protocol claim.
- Three focused tests passed including actual short native LBM and split/diagnostic/rollout tests; Ruff clean. Fitted ROM SHA256 `a1e0979bfe88477bd0c45290511f19447ea846ca97149e23a27d427a91e04479`; plan SHA256 `55b95113b36371d6dc4f2acf1f37251bcb231f3fc3a564d27deebf8f8c478710`. All ten snapshot file hashes stored in report. Actual raw numerical datasets, locked predictions and compact model/visualization archived separately.
