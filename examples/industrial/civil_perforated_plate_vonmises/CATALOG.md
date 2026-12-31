## Direct library usage (experimental)

```python
from pinneapple_hub.zoo.civil_perforated_plate import load, load_case, info, dataset_info
m=load()
case=load_case(16)
sigma_vm_pa=m.predict(case['parameters'], case['center'])
```

The dedicated module checks SHA-256 of the model, dataset manifest and every requested FEM file. All 80 full source NPZ/metadata files are bundled in the draft; no external download. Global `pp.zoo.load(name)` registry/packaging and full suite have not yet been qualified; this is a direct scoped adapter rather than a claim those shared paths work. Dataset replicability is documented in the example. Numerical-only APPROVED; industrial REVIEW.
