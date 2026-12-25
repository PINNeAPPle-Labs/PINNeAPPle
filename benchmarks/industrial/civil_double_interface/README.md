# Low-load civilian double-interface laboratory coupon

Independent campaign for existing `calculix_contact:junta_dupla`; legacy API unchanged. The model is three ordinary homogeneous square coupons with two conforming friction interfaces, no actual fastener modeled. This study adds independent instrumentation of the upper restraint and middle pull face because the existing legacy double-saturation check doubles the bottom reaction, not a separate pull measurement. Geometry, loads and material are unchanged by instrumentation. Only low-load static numerical classroom service, not load rating, strength qualification or an experimentally calibrated joint.

## Reproduce

```sh
python benchmarks/industrial/civil_double_interface/run.py --out ./coupon-results --generate-only
python benchmarks/industrial/civil_double_interface/run.py --out ./coupon-results --fit-existing
pytest -q tests/test_civil_double_interface.py
```

Install CCX and set CCX_BIN. CCX 2.20 executed the study; existing six contact module blob hashes match base dad98a96e4a5185e396e963622db7dd45ea19aa4. The INP files contain actual element connectivity and initial geometry, FRD/DAT/status/log are native; no standalone CAD created. Units mm, N, MPa. The campaign is twenty independent geometry groups, split fixed 12/4/4 before simulation. Four additional mesh levels (3,4,6,8 cells per axis per coupon) compare maximum nodal contact pressure, not a universal convergence claim.

## Results

- 20/20 successful cases and 180/180 native checks, including 80 new independent signed horizontal reaction checks. Max respective relative errors lower, upper and middle pull: 4.178e-6, 6.391e-6, 3.533e-6. Signed horizontal reaction imbalance 3.776e-7.
- Native contact peak pressure (MPa), mesh 3/4/6/8: 0.157037/0.160676/0.164398/0.165833. Final difference 0.8653%, below declared 5% sensitivity criterion.
- MLP 8-64-64-2 GELU, 4,866 parameters, 80 epochs with train-only input scaling. 98 initial interface nodes per geometry. Predict pressure and shear magnitude normalized by nominal pressure; train-only spatial mean baseline.
- Locked pressure L2 0.143109 vs 0.076592 baseline; shear L2 0.111015 vs 0.234880 baseline. VeriPhysics **REJECT**, 184 passed, 5 failed, 2 not run. Failed accuracy, pressure baseline, Coulomb cone, and approximate prediction nodal integral. No tuning on the locked set. Figure shows both actual interfaces and errors.
- Nodal quadrature is approximate and not a replacement for measured CCX reactions. Full surrogate equilibrium and measured experimental validation not run. No claim of physical approval.
- 3 focused tests passed, including native CCX, Ruff clean. Dataset SHA256 `e175cda3052f7940c06b7b7ed3ea2a2ebf0a79bf3d1ecb202c351cdfced984dc`; checkpoint SHA256 `e7f35461c65e5d53caf4eaed42d857e185983aacc643fb0678c8ea24bbade811`. Raw inputs/fields, dataset/checkpoint and plots archived separately. Only project-native simulated data, no external measured sources.
