## Direct experimental catalog usage

```python
from pinneapple_hub.zoo.civil_industrial_geometry import info, load_case, case_report, step_path
case=load_case('petroleum_elbow',4)
print(case['vm']/1e6)  # sampled stresses in MPa
print(step_path('manufacturing_fixture',4)) # SHA-verified physical millimetre CAD
```

All corrected STEP and FEM labels for 18 distinct geometries are checked against a catalog manifest. The fine-mesh data and failed attempts are included; wrong-unit raw diagnostics intentionally omitted from public assets and retained only in the separate reproducibility archive. The shared datasets registry and installed-package wheel have not yet been independently verified; the direct module is scoped and tested. This dataset is a pilot for future surrogate models, not a trained model or industrial qualification.
