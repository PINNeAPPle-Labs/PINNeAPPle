# Experimental 3D surrogates and guarded CFD

These are opt-in Python modules. Nothing here selects a production model, fetches weights or enables remote inference automatically.

## Dense fields and geometry models

Install the corresponding upstream project in your training environment. Check its code, checkpoint and dataset terms separately.

- [Tadpole](https://github.com/tum-pbs/tadpole) exposes the autoencoder and encoder. Use reconstruction targets for the autoencoder. It is not a time stepper.
- [P3D](https://github.com/tum-pbs/P3D) exposes P3D_S. Supply a trained state before inference.
- [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) provides experimental SMART and ISLA. Use their native geometry and query inputs, not the dense wrapper. Pass model constructor options from the corresponding external aerodynamics recipe.

```python
from pinneapple_neural.architectures.physics3d import build_3d, volume_forward, online_pairs

model = build_3d("p3d_s", channel_size=4, channel_size_out=4)
# For a configured solver and floating tensor [B, 4, D, H, W]
def train_epoch(step, initial, optimizer):
    for x, target in online_pairs(step, initial, 10):
        optimizer.zero_grad()
        loss = (volume_forward(model, x) - target).square().mean()
        loss.backward()
        optimizer.step()

ae = build_3d("tadpole", size="B")
# Optional local weights via weight_encoder= and weight_decoder=
```

The stream keeps only current step data. Use a solver that returns a field with identical shape and consistent units, normalization and boundary conventions. For geometry models use build_3d("smart", **config) or build_3d("isla", **config).

## Out-of-domain screening

```python
from pinneapple_analysis.benchmark.knn_ood import KNNDomain

score = KNNDomain({"speed": [1, 2, 3, 4]}, {"speed": [1.4, 2.6]}, k=1)
print(score.outside({"speed": [2, 12]}))
```

Pass score as ood_score to pinneapple_analysis.benchmark.validity.study. Calibrate on held-out representative operating points. This threshold flags distance only. It cannot certify physical accuracy.

## Pressure proposals

Wrap a callable returning a full pressure guess or a POD/learned guesser in
pinneapple_simulation.accelerated_foam.guarded.GuardedWarmStart and register that object in the existing GuessServer.
Only use uncoupled systems. Coupled interfaces must be excluded at the source when the wire format omits their count.
The guard only checks the initial residual. Always verify final convergence, field errors and total runtime.

Run `python examples/cfd/guarded_pressure_sequence.py` with PINNeAPPle installed.
On a synthetic 128-cell, 20-step manufactured Poisson sequence with Jacobi PCG,
18 extrapolations passed the guard. PCG used 1585 iterations versus 1504 from the previous field.
Both matched the reference within 1e-7 absolute error. No acceleration was demonstrated.

## DoMINO

With [PhysicsNeMo-CFD](https://github.com/NVIDIA/physicsnemo-cfd) and a running DoMINO NIM,
call `pinneapple_tools.nvidia.cfd_inference.domino_infer("car.stl", 38.89)`.
The mesh is sent to localhost:8000 by default. Override endpoint only for a service authorized to receive the geometry.
