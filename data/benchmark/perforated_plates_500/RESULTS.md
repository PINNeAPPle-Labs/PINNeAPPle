# Results on the perforated plates

Mean relative error on the 51 test plates, averaged over three seeds; lower is better and the best value of each column
is in bold. Stress and displacement are relative L2 per plate. Peak stress is the relative error of the highest von Mises
stress more than 20 mm from the clamp.

| Model | Parameters | von Mises stress | Runs (seed 0 / 1 / 2) | Peak stress | Displacement | Training time |
|---|---|---|---|---|---|---|
| `ptv3` | 8.12 M | **0.182** | 0.178 / 0.183 / 0.184 | **0.105** | 0.094 | 43 min |
| `ptv3_light` | 0.68 M | 0.186 | 0.188 / 0.183 / 0.188 | 0.127 | 0.091 | 40 min |
| `geo_transolver` | 1.14 M | 0.234 | 0.233 / 0.241 / 0.228 | 0.217 | 0.100 | 46 min |
| `transolver` | 0.64 M | 0.235 | 0.241 / 0.250 / 0.215 | 0.273 | **0.083** | 10 min |
| `geotokens_tuned` | 0.09 M | 0.247 | 0.245 / 0.248 / 0.247 | 0.242 | 0.085 | 4 min |
| `geotokens` | 0.47 M | 0.273 | 0.272 / 0.273 / 0.273 | 0.272 | 0.083 | 9 min |
| `serialized_point_regressor` | 0.28 M | 0.278 | 0.273 / 0.282 / 0.279 | 0.253 | 0.108 | 13 min |
| `edgeconv` | 0.85 M | 0.314 | 0.297 / 0.327 / 0.319 | 0.322 | 0.117 | 26 min |
| `pointnet_wide` | 15.76 M | 0.319 | 0.320 / 0.319 / 0.318 | 0.390 | 0.107 | 40 min |
| `fno` | 0.92 M | 0.320 | 0.321 / 0.319 / 0.320 | 0.276 | 0.127 | 4 min |
| `transolver_lite` | 0.15 M | 0.320 | 0.322 / 0.324 / 0.314 | 0.411 | 0.102 | 3 min |
| `deeponet` | 0.08 M | 0.332 | 0.333 / 0.331 / 0.331 | 0.408 | 0.092 | 1 min |
| `crash_solver` | 0.57 M | 0.334 | 0.335 / 0.331 / 0.336 | 0.376 | 0.106 | 6 min |
| `pointnet` | 0.22 M | 0.394 | 0.372 / 0.421 / 0.389 | 0.438 | 0.172 | 2 min |
| `gno` | 0.14 M | 0.404 | 0.405 / 0.404 / 0.404 | 0.441 | 0.169 | 2 min |
| Reference that never sees the holes | – | 0.321 | – | 0.381 | 0.104 | – |

Every model had the same split, the same 2,048 nodes per plate and the same settings: `epochs=30, batch_size=1, lr=1e-3,
patience=15, scale="small"`, with no search per model. More epochs could change the order. Times are from one RTX 3060
laptop GPU, December 2026. The last row is a pointwise gradient-boosting model that reads everything but the holes.

```bash
python benchmarks/perforated_plates.py runs/plates --models ptv3 ptv3_light transolver
```

reruns the rows it names. The training is seeded but not deterministic on a GPU, so expect close scores, not equal ones.
