# Civil industrial fixture 3D research catalog

This opt-in catalog is **not part of the approved/verified model zoo**. All numerical models retain their prior experimental REVIEW or REJECT. No experimental measurements, bolt contact/preload, plasticity, fatigue, manufacturing inspection or industrial certification are claimed. The source dataset is generated civil industrial CAD/native P2 FEM; no customer geometry.

```python
from pinneapple_hub.zoo import civil_fixture_3d as research

research.info()                    # 76 distinct FEM cases, eight frozen models
research.list_cases('flange')
research.list_models()
case = research.load_case('flange_new_external_20270101', include_cad=True)
result = research.predict_case('flange_new_external_20270101', model='deeponet')
# result['status'] == 'REJECT'; production_qualified == False
# nodes_mm, predicted_von_mises_mpa, stored FEM in case['fields']
# Optional CAD bytes: case['step'], case['stl']; no archive extraction.
```

Other names: `mount_mlp` (specialist, REVIEW), `mlp`, `deeponet` residual, `fno` residual, `full_deeponet` and `full_fno` raw operators, `ood_family_flange_deeponet` and `ood_family_flange_fno` (diagnostic-only, explicit opt-in; excluded flange topology refused). All non-specialist models REJECT. `load_ood_geometry()` returns a real unseen U-clevis CAD and explicit refusal, no invented stress.

## Dataset and artifacts

- 33 original mounting fixture FEM cases; 27 overlap the later multifamily study. That study added 40 actual geometries (total 67 in the multifamily corpus), and the independent inference-only benchmark added three. The union is **76 distinct native FEM cases**. Every case stores actual STEP, STL, CAD spec, tetrahedral mesh, nodal stress and reference metadata; original and later train/validation/test memberships preserved in the case manifest. The three final cases also carry geometry-only query arrays, frozen predictions and exact-node comparison fields. Their outputs were frozen before independent FEM; no new training. No old held-out geometry reintroduced into training.
- Dataset manifest, SHA-256 per archive and inner STEP/field member, numeric NPZ with `allow_pickle=False`, no arbitrary extraction. `geometry_guard.json` records each model's actual train/validation geometry distance envelope; unsupported or out-of-range queries fail closed. The 45 residual reference feature arrays are deterministically reconstructed from the same hashed native FEM case archive to avoid a second copy of training stress; all four required arrays compared byte-for-byte to exported reference arrays.
- Models are actual numeric state dicts (complex Fourier arrays supported) and learned normalization/scaler coefficients; no pickle/joblib published. Raw and family-excluded research checkpoints are preserved with training IDs and metrics. All nine fresh residual/MLP outputs replay exactly; two raw operator held-out predictions and six specialist held-out predictions also replay exactly. No new favorable results used for selection. Inference data are geometry/BC only, legal solid mask retained; FEM targets separate.
- Actual Blender panels are bundled under dataset `visuals`; the local peak mesh evidence is in `local_peak_summary.json`. Prior max stress remains unconverged on sharp/nominal BC fixture concentrations; models remain REVIEW/REJECT, UQ wide. Files are available in the source checkout; this PR does not release PyPI or deploy Studio. Package-size validation is required before the next wheel release because the complete binary dataset is large.

For the final three geometries, actual relative nodal L2 errors (MLP / DeepONet / FNO): mount 46.5/21.1/23.9%; angle 45.1/30.7/30.1%; flange 39.9/14.7/16.7%. Peak error is still material, especially the angle. Do not use as structural safety approval.

The two actual historical prediction archives can be read with `research.load_historical_predictions('cycle1')` (lists members) and `research.load_historical_predictions('cycle1', member_name)` (numeric arrays). Nine additional local fixture refinement field archives, fixed CAD/previous reference mesh and actual common-coordinate stress probes are committed under `examples/industrial/civil_fixture_3d_local_peak_evidence/`, outside the wheel. Their manifest records SHA-256. These are separate numerical evidence, not extra independent training geometries.
