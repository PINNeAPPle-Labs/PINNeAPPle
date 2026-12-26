# PhysicalSample integrity before supervised training

The existing `pinneapple_data.validators.validate_physical_sample` now understands both the real current `PhysicalSample(state, schema, domain, provenance)` and legacy `fields/coords/meta` records. `UPDDataset.validate` aggregates these findings. This is an input-integrity gate, not a solver convergence calculation, experimental verification, or a physical/industrial qualification.

## Validate before training

```python
from pinneapple_data.physical_sample import PhysicalSample
from pinneapple_data.upd_dataset import UPDDataset

# samples are the actual imported samples, not manufactured replacements.
dataset = UPDDataset(samples)
report = dataset.validate(
    units_policy="strict",
    expected_units={"pressure": "Pa"},
    time_dims=["time"],
    raise_on_error=True,
)
training = samples[0].to_train_dict(
    x_vars=["velocity_x"],
    y_vars=["pressure"],
    coords=["time"],
    time_dim="time",
    expected_units={"pressure": "Pa"},
)
```

Use the true field names, axes and physical units of your dataset. No unit conversion is implied. `expected_units` is an explicit contract: pressure scale, offsets and gauge/absolute reference matter, even if dimensionality matches. Missing required units are errors with strict policy (warnings with warn policy); contradictory declared units are errors. A modern sample no longer warns about a nonexistent legacy `meta.upd.version`. Unknown solver status is not a proven convergence result.

The validator reports nonfinite numeric fields and coordinates (including invalid datetime coordinates and masked unknown values), explicit unsuccessful/incomplete run status or nonzero solver return code, requested monotonic-coordinate violations, duplicate/non-increasing actual time axes, and conflicting domain/xarray coordinate declarations. For the existing explicit `vertices`/`faces` positional mesh format it catches noninteger or out-of-bounds connectivity; other mesh conventions, native IDs and geometric quality remain the responsibility of the existing bundle/CAE validators. Use the existing schema/bundle gates for full meshes, connectivity and physical verification. This path does not guess the meaning of arbitrary native IDs or repair missing fields.

`to_train_dict` now pairs xarray fields by their actual named axes, using the first input field's dimension order (or requested time-first order). Equal raw shape is insufficient. No broadcasting, resampling or interpolation is implicit. An absent requested coordinate, mismatched axis names, nonfinite selected label, explicit failed solver status or conflicting known metadata blocks conversion. Dict/Torch states preserve supplied positional order and tensor gradients; the bridge checks row count, not guessed named axes or mesh interpolation. Non-selected fields are not scanned by the training bridge; validate the entire dataset separately first. Coordinate and field scans may materialize lazy arrays.

## Verified regression

On the prior exact main, equal-shape fields with dimensions `(x,y)` and `(y,x)` incorrectly paired different observations, and a real `PhysicalSample` with NaN and failed status produced zero dataset validation errors. Adding a range check raised `AttributeError` because the validator accessed legacy attributes that do not exist. The corrected public APIs align the equal-shaped fields, report both data and run errors, and handle numeric range checks without the attribute error.

The focused suite includes 27 new neutral synthetic integrity fixtures and 39 existing sample, compression and bundle/schema tests (66 passing). A separate tensor-only legacy smoke passed without optional xarray installed. No CFD/FEA run or industrial dataset was created, and no physical claim is inferred from these fixtures.
