# Civil planar sliding contact coupon

Independent new campaign for existing `calculix_contact:bloco_plano`. The registry and API are unchanged. This is low-load laboratory numerical verification, not a test of an actual product, industrial qualification, friction calibration or strength/rating calculation. No wear, plasticity, variable friction, experimental data or hardware design is claimed.

## Reproduction

With PINNeAPPle available and CalculiX CCX installed, set `CCX_BIN` to that executable. Run:

```sh
python benchmarks/industrial/civil_planar_contact/run.py --out ./coupon-results --generate-only
python benchmarks/industrial/civil_planar_contact/run.py --out ./coupon-results --fit-existing
pytest -q tests/test_civil_planar_contact.py
```

The 20 geometry groups and 12/4/4 train/dev/locked split are deterministic and declared before execution. CCX 2.20 generated the native labels; four additional mesh levels (3, 4, 6, 8 cells per direction per block) were run for an independent nominal coupon. Native inputs, FRD/DAT/status/log, initial interface coordinates, normalized traction fields, plan and report are preserved. Actual C3D8 meshes are in the INP; no standalone CAD file was produced. The new study reuses existing contact solver routines; no change to legacy solver physics. All six contact module blobs used match base SHA 0e914040dd53f90967071ae42905a45d7eff65c9. Native units mm, N, MPa. Input coordinates are initial, not deformed target coordinates.

## Executed evidence

- 20/20 new designs converged; 100/100 original contact checks passed. Independent analytic total normal reaction P A and saturated tangential reaction mu P A had worst relative deviations 3.475e-6 and 8.185e-6. Pointwise Coulomb ratio excess max 2.10e-6.
- Mesh peak pressure levels: 0.167072, 0.167123, 0.166790, 0.166793 MPa; final difference 1.799e-5 relative, below declared 5%. This is a mesh sensitivity measurement, not general convergence proof for all quantities.
- 4,866-parameter GELU MLP (8-64-64-2), 80 epochs, train-only input scaling, 49 initial interface nodes per geometry. Targets pressure and magnitude of shear normalized by nominal pressure. Baseline is train-only mean at matching normalized spatial node.
- Locked relative L2: pressure 0.252772 vs baseline 0.129872; shear 0.245151 vs baseline 0.333700. VeriPhysics report **REJECT**, 103 passed / 6 failed / 2 not run. Pressure baseline, accuracy, nonnegativity, Coulomb cone and predicted nodal integral fail. No model tuning on locked groups.
- The nodal trapezoidal pressure integral is an approximate surface diagnostic, not a replacement for exact CCX support reactions. Full surrogate body balance is not available, because body stresses and support reactions are not predicted. Experimental validation not run.
- Three focused tests passed with native CCX installed. Ruff clean. Dataset SHA256 `7f120aacba13aca0daf83f82fac5c6502ed93785c5d7d3dd05b30b9fa6054de0`; checkpoint SHA256 `9cb201a2c0453ead660017f4f7628dd1e0159566ba9d2c6abd4607b84e81fb48`. Raw and model packages archived separately. No model or data in Git.

The project-native dataset is synthetic simulation data; no experimental or external proprietary source data are asserted.
