# Civil low-temperature bonded-layer coupon

Complementary actual 3D numerical study for `multiphysics:bimetal_strip`, whose existing reduced through-thickness conduction/beam theory and coupling API are unchanged. Here two conforming bonded layers share nodes in a 3D mesh; native steady DC3D8 heat conduction feeds actual C3D8I elastic response. One-way transfer only, fixed low-temperature classroom coupon, no device actuation/control design, no strength/safety rating, no industrial or measured validation. Illustrative material constants; no temperature-dependent constitutive claims.

## Reproduce

Native CalculiX 2.20 on PATH; `UCX_VFS_ENABLE=n` where needed.

```sh
python benchmarks/industrial/civil_bonded_thermal_coupon/run.py --out ./bonded-results --generate-only
python benchmarks/industrial/civil_bonded_thermal_coupon/run.py --out ./bonded-results --fit-existing
pytest -q tests/test_civil_bonded_thermal_coupon.py
```

Existing native mesh/solver/FRD source blobs match base 6d1c2c422b9a8aff11a62aad049955d97bfdf896. Native thermal and elastic INP/FRD/DAT/status/log, material regions, geometry/connectivity, temperature, heat reactions, displacements, stresses and strains archived. No standalone CAD claim. Native nodal temperature is passed to mechanics, not replaced by analytical field. Independent piecewise conduction reference and exact three-point quadrature laminate-integral reference, including uniform-temperature Timoshenko limit test. Native support reaction force and moment checked; this is not a full mechanical energy ledger or experimental validation.

## Executed evidence

- 16/16 actual geometry groups, two native solves each. Worst direct heat reaction conservation zero (within stored precision), heat flux reference relative gap 1.353e-6, maximum temperature discrepancy 0.0004983 K; normalized mechanical global force and moment balance max 1.102e-6 and 3.705e-8. Support displacement zero.
- Mesh family 48/288/1,536 hexahedra with 117/500/2,205 nodes. Native interior curvature 0.274956/0.305596/0.313244 1/m vs independent laminate 0.315795 1/m. Coarse reference gap 12.9322% (retained); final mesh change 2.50275%, fine discrepancy .8080%, all sixteen nominal campaign curvature discrepancies ≤4.532%. Numerical sensitivity only.
- 16 whole-geometry groups fixed 10/3/3 before execution. 4,930-param GELU MLP 9-64-64-2, 80 epochs, train-only input scaling and mean spatial baseline; 500 initial nodes per sample. Targets dimensionless scaled temperature rise and vertical displacement; not full 3D mechanical tensor prediction.
- Locked T relative L2 .125770 vs .168242 baseline; displacement .121219 vs .135265 baseline. VeriPhysics **REJECT** 116 passed, 4 failed, 2 not run. Both accuracy criteria fail, root displacement and temperature bound violations retained. No locked tuning. Full surrogate balances and experiment not run.
- Three focused tests pass (actual native thermal/elastic and analytical uniform-temperature check), Ruff clean. Dataset SHA256 `6efd06cadcbca2617ee9238516516aff47300538b44e992db3991adc7e0322d7`; checkpoint SHA256 `49dacf8896521fd369300992e8b1eb968ce7610b59a60b47f8c1b3ab80dfc48a`. Native fields and actual 3D plot/data/model archived privately. No production qualification.
