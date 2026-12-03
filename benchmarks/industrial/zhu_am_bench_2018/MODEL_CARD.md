# PINNeAPPle models: Zhu et al. / NIST AM-Bench

## Trained 1D similarity PINN

[Three seeds, pickle-free weights](models/pinneapple-zhu-1d-seeds.npz) ·
[Manifest/SHA-256](model_manifest_1d.json) · [Results and figure](RESULTS_1D.md)

Three PINNeAPPle ModifiedMLP blocks (width 18, three layers, six Fourier
features apiece) represent graphite, solid aluminum and liquid aluminum.
An endpoint-constrained construction imposes the known temperatures,
and two scalar parameters represent contact temperature and the moving
solid–liquid interface. Input is the dimensionless similarity coordinate
`eta = x/(0.01 sqrt(t))` for SI x/t, bounded to [-8, 8]. The output is
temperature (K); the interface coordinate is converted back to meters
with the same scaling. No temperature or phase-front labels were used.
See the run for the equations, 800 Adam steps and 500-step LBFGS budget,
and three seeds 42/43/44. This is not the article's unconstrained
space-time network.

To load, add this benchmark directory to the Python path, then call
`checkpoint_1d.load_model(path, seed)`. Evaluate `model.predict(eta)` on
a float64 NumPy array within the declared similarity range. The artifact
was exported on a deterministic rerun that matched the published front
coefficients and passed exact prediction parity after reload. No
checkpoint from the initial experiment was retained.

## Deterministic 3D controls (no trained neural weights)

- [Gaussian conduction configuration and fitted B coefficient](conduction_reference_results.json);
  rerun [the solver](conduction_reference.py) with the versioned reference cases.
- [Two enthalpy grids, fitted B coefficients and energy traces](enthalpy_control_results.json);
  rerun [the solver](enthalpy_control.py) with the same reference cases.

Neither deterministic control represents 3D liquid flow. Both fail the
near-source temperature applicability check; the supervised 3D PINN
was not reproduced and there are no such weights to publish.
