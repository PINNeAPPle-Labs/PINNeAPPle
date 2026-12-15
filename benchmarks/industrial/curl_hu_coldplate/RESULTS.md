# Measured result: 400 untouched CFD cases

Input reference: Curl & Hu ([paper](https://doi.org/10.1016/j.aitf.2026.100040),
[CC0 mirror](https://huggingface.co/datasets/UARK-NED3/ColdPlate-CFD-2000sims)).
Source snapshot and commands are in [README](README.md); metrics and sealed check entries
are in [results.json](results.json). Three data-free protocol tests passed.

| Method | MAE (K) | RMSE (K) | R² (flattened) | Mid-plane peak MAE (K) |
| --- | ---: | ---: | ---: | ---: |
| Development mean field | 12.041 | 14.616 | 0.898698 | 13.146 |
| POD + ridge | 1.359 | 1.855 | 0.998369 | 3.293 |
| POD projection (oracle using held-out targets) | 0.849 | 1.277 | 0.999227 | 2.897 |
| PINNeAPPle POD-NN, seed 42 | 1.448 | 1.973 | 0.998155 | 3.196 |
| PINNeAPPle POD-NN, seed 43 | 1.368 | 1.854 | 0.998370 | 3.061 |
| PINNeAPPle POD-NN, seed 44 | 1.439 | 1.930 | 0.998234 | 3.130 |

The authors' released reference reports RMSE **1.94 K**, MAE **1.46 K**, and R²
**0.998**. Seed 42 exceeded the published rounded RMSE (+0.033 K).
POD retained **99.323%** of development variance,
versus **99.32%** reported. The PINNeAPPle implementation uses PyTorch rather
than the released Keras training procedure; these are not identical weights.
The lowest error among the deployable methods (excluding the POD oracle)
must be judged using the table, not inferred from model complexity.

Seed 42 mid-plane RMSE: **1.873 K** inside and
**2.388 K** outside the development axis-aligned box
(70/400 outside). Spread across seeds averaged
**0.435 K** per node/case; this is not an uncertainty calibration.

Runtime: AMD EPYC 9V74 80-Core Processor, one thread, Python 3.12.16, PyTorch 2.15.0+cpu,
NumPy 2.5.5. POD fit **0.080 s**; seed 42 neural training
**2.431 s**; median prediction for all 400 inputs
**9.943 ms** across ten repeats. This excludes
data download/loading and is not a comparison against a commercial CFD solver runtime.

Evidence checks: `split_integrity`: passed, `temperature_sanity`: passed, `published_rmse_reference`: failed. The published RMSE comparison is a reproduction
diagnostic, not a signed engineering tolerance. No valid evidence for full 3D
mass/energy conservation, PDE residuals, mesh convergence, calibrated
predictive uncertainty, or validation against experimental measurements
was produced. The study is a method-level replication with simulation-only
references, not a new CFD solve or an industrial qualification.
