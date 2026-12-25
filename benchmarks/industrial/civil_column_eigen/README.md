# Civil educational slender-column eigenvalue verification

Complementary low-scale abstract linear elastic eigenvalue specimen for `lab_calculix:buckling_column`. The original nominal laboratory geometry/material is not revalidated, and the registry/API are unchanged. This study uses an illustrative homogeneous material and small mathematical similarity specimens, solely to compare a native three-dimensional eigenproblem against the classroom Euler fixed-free formula and mode shape. No real column design, rating, material calibration, post-buckling response, nonlinear collapse or actual safe operating load.

## Reproduce

Native CalculiX 2.20 on PATH (set UCX_VFS_ENABLE=n if the runtime emits VFS diagnostics):

```sh
python benchmarks/industrial/civil_column_eigen/run.py --out ./column-evidence
pytest -q tests/test_civil_column_eigen.py
```

A fixed deterministic 16-specimen numerical verification set and three independent nominal mesh levels. Actual C3D8I connectivity, INP, native FRD/DAT/status/log and numerical eigenmode arrays archived. The solver writes a reference-state displacement before the two physical eigenmode fields. The independent reader verifies the two numbered DAT eigenvalues against exact FRD tags and excludes the initial reference state. A tamper test deliberately mismatches tags and fails closed; no registry/parser changes.

## Executed evidence

- 16/16 native verification cases. Worst eigenvalue/reference error .3562%; modal shape residual .1212%; pair split 0 and lateral mode orthogonality residual 4.092e-9; base eigenmode displacements zero.
- Three mesh sizes 80 / 360 / 960 C3D8I elements (189 / 656 / 1,525 nodes). Final relative eigenvalue change .1137%, fine eigenvalue discrepancy from analytical .2374%, fine shape residual .0862%. These are numerical reference measurements, not real operating safety or experimentally validated predictions.
- VeriPhysics **REVIEW**, 87 passed, 2 not run. No experimental data. A learned model is deliberately not trained: the closed-form analytical baseline and native eigenproblem are the actual educational benchmark; no fabricated weights or epochs. All 16 are independently verified rather than used to fit or select a model.
- Three focused tests pass including real native CCX and tampered tags, Ruff clean. Dataset SHA256 `a6946cfb4fd8e1ac2d4654acb28731f16325a0c28e53399f4a93264bfb632fb2`. Actual geometry from INP mesh, no standalone CAD asserted. Native/compact packages contain reference and numerical results and plots, no model checkpoint.
