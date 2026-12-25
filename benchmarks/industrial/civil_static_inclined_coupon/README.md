# Civil static inclined contact coupon

Separate numerical classroom reference for existing `calculix_contact:rampa`, using only a low-load stationary equilibrium subset far from sliding transition. No dynamic sliding, trajectory, impact, optimization, equipment rating, or hardware qualification. Existing API unchanged. Nonconvergence is not considered physical evidence: any failed native solve stops the campaign. The specimen is homogeneous elastic and out-of-plane motion restrained by legacy boundary conditions. No actual gravity-driven motion predicted.

## Reproduce

```sh
python benchmarks/industrial/civil_static_inclined_coupon/run.py --out ./coupon-results --generate-only
python benchmarks/industrial/civil_static_inclined_coupon/run.py --out ./coupon-results --fit-existing
pytest -q tests/test_civil_static_inclined_coupon.py
```

CCX 2.20 native simulation; set CCX_BIN. The six contact source blobs match base 36e972dbfa756791761f9125eb17ce43bf5668d5. Twenty unique geometry groups fixed before simulation, 12/4/4 split. Four separate mesh refinements. Actual native INP elements/connectivity, coordinates, FRD/DAT/status/log archived; no separate CAD generated. Normalized surface pressure denominator accounts for projected area and resolved normal load. No external measured data.

## Executed evidence

- 20/20 native solutions, 180/180 per-case checks. Added independent signed horizontal and vertical support equilibrium and projected normal/tangential components, max respective relative errors 7.867e-14, 1.945e-7, 1.905e-7, 3.922e-8. This is numerical equilibrium, not experimentally verified friction.
- Mesh 3/4/6/8 per direction; peak pressure 0.0689858/0.0662932/0.0609520/0.0575819 MPa. Final change 5.8527% exceeds predeclared 5% tolerance: **mesh sensitivity unresolved**. No tuned threshold, no claim of convergence, no extension to unstable regions.
- MLP 8-64-64-2 GELU, 4,866 parameters, 80 epochs train-only input scaling. Inputs initial coordinates and prescribed geometry/material/load parameters, outputs normalized nodal pressure and shear magnitude. Baseline train-only spatial mean.
- Locked pressure relative L2 .226601 versus .071933 baseline; shear .260692 versus .199187 baseline. VeriPhysics **REJECT**, 183 passed/6 failed/2 not run. Both accuracy and baseline comparisons fail, approximate predicted nodal integral error .319959 and failed native mesh criterion. Full-body surrogate equilibrium and experiment not run.
- Three focused tests including actual CCX pass, Ruff clean. Dataset SHA256 `36dd405413e9b7f9e2e4674a03f4c589f705d074e6ec453db3266653acea27c9`; checkpoint SHA256 `fb26eb0770d8d71b1464ba98bcf17d367e811560e39b8a57ad27c3fa95772093`. Native and compact artifacts preserved separately. No locked tuning or industrial validation.
