# PINNeAPPle POD-NN: dual-chip cold plate

[Weights, POD basis and scalers](models/pinneapple-coldplate-pod-nn.npz) ·
[Manifest/SHA-256](model_manifest.json) · [Measured results](RESULTS.md)

The model uses PINNeAPPle POD (four spatial modes) and a 6→64→64→32→4
MLP with ReLU, dropout 0.1 on the first two hidden layers and L2
regularization. It maps two chip heat fluxes, two inlet mass flow rates,
and two inlet temperatures to 11,110 midpoint-plane temperatures in K.
Exact input order is in the manifest; units are W/m², kg/s and K
respectively. The output node order is `yz_nodes_xyz_m` in the archive.
The bundle includes the POD basis and mean, input/latent scaling,
the fitted linear ridge comparator, and weights for seeds 42/43/44.

Use `checkpoint.load_model(path, seed)` and `checkpoint.predict(model, transforms, conditions)`
with the benchmark directory on the Python import path. The original
protocol uses CFD case IDs 1–100 for development, with 80 fitted and 20
validation cases; all 400 official test fields are held out. This bundle
was rebuilt from the pinned original data using the documented runner.
Reported POD-NN and ridge errors matched the earlier run; reloading all
three neural checkpoints reproduced test predictions exactly.

This is a 2D simulation-reference benchmark, not a volumetric CFD solver or
experimental validation. Use only the documented geometry and supported
conditions. The 1.973 K seed-42 RMSE and boundary limitations are in the
linked report.
