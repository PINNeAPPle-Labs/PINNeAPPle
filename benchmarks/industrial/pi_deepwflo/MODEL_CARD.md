# PINNeAPPle FNO: PI-DeepWFLO field baseline

**Artifact:** [pinneapple-fno-seed42.npz](models/pinneapple-fno-seed42.npz) ·
[architecture/configuration and SHA-256](model_manifest.json) ·
[measurements and exact split](wind_fno_results.json)

## Model and intended use

A compact PINNeAPPle `FNO2d` maps turbine coordinates and a supplied
uniform upstream streamwise velocity to two **steady 2D** velocity planes.
It is a coarse-resolution research baseline for visualizing and comparing
wake fields in the public CFD archive. It is not the authors’ PI-DeepWFLO
architecture, a CFD replacement, or a site-design or AEP tool.

- Three Fourier blocks, width 16, 8×8 retained spectral modes, normalized
  coordinates appended internally, and five padding cells at the end of
  each axis. The two output channels are `u / Uin − 1` and `v / Uin`.
- Input shape `(N,2,50,50)`. Channel 0: turbine occupancy counts on the
  50×50 grid (native rotor pixel locations divided by 8 and binned by
  integer index; rows crosswind, columns streamwise), Gaussian blurred
  with sigma 0.7 coarse cells and multiplied by 4. Channel 1: a constant
  plane of upstream velocity `Uin/15`. The supplied Uin is in m/s and
  must not be inferred from interior test velocities.
- Targets were block averages of the two 400×400 CFD velocity arrays,
  normalized by the corresponding inlet. AdamW, 0.002 learning rate, batch
  8, 32 CPU epochs, seed 42, normalized MSE based on training standard
  deviations; choose the minimum validation-loss checkpoint. No additional
  physics loss was used. The layout-group split was 96/16/16.
- This checkpoint is a deterministic re-execution with artifact export,
  not a file retained from the earlier run. The previous split and every
  reported metric matched exactly. Reloading the saved checkpoint in a
  fresh model reproduced the 16 test predictions element-for-element.

## Reload and infer

The archive stores NumPy tensors, including the FNO's complex spectral
weights. No pickle is used. The loader verifies keys, sizes, types, and
finite values. Check the file hash against the model manifest if
transporting the artifact. In a PINNeAPPle/PyTorch environment from the
repository root:

```python
import sys
from pathlib import Path

sys.path.insert(0, "benchmarks/industrial/pi_deepwflo")
from model_artifact import load_weights, predict_physical

model = load_weights(Path(
    "benchmarks/industrial/pi_deepwflo/models/pinneapple-fno-seed42.npz"
))
# prepared_input: float32 tensor with the two inputs documented above
# inlet_m_s: one positive upstream velocity per batch element
uv_m_s = predict_physical(model, prepared_input, inlet_m_s)
```

## Evidence and limitations

The held-out wake-only streamwise RMSE was 0.683 m/s versus 1.236 m/s for
the training mean. Global streamwise RMSE was 0.308 m/s and crosswind RMSE
0.202 m/s. The model smooths near-turbine deficits. These are 16 public
simulation layouts, not field measurements; no generalization beyond the
provided layouts or inlet range (2.54–14.99 m/s) was established. No AEP,
pressure, turbulence, momentum residual, or 3D continuity claim follows
from the artifact.

See the [frozen-model power-proxy ranking diagnostic](RESULTS_POWER_PROXY.md) for rotor-sampling sensitivity and limitations.

See [the planar-loss ablation](RESULTS_PLANAR_ABLATION.md) for the matched three-seed test. Its five new model files and their SHA-256 hashes are linked from the result.
