# 14 — Multi-architecture benchmark

`pinneapple_arena.fieldbench` runs one experiment: several architectures, the same data, the same wall-clock
budget, several seeds, and one leaderboard on disk. The benchmark's own `protocol.run_benchmark` scores one table
for one seed; a study someone can defend needs repeats, a budget, and a record. `pinneapple_arena.fieldbench.memory`
closes the other half of the question — parameters, training footprint and the measured resident-set change per
trial — so the ranking is accuracy *beside* cost, not accuracy alone. Reach for this when you have to choose between
families on your own data rather than on a paper's.

## The experiment

```python
import json
import tempfile
from pathlib import Path

import numpy as np

from pinneapple_arena.fieldbench import ExperimentSettings, OpenDatasetSpec, run_experiment

root = Path(tempfile.mkdtemp())
(root / "cases").mkdir()
rng = np.random.default_rng(0)
entries = []
for i in range(6):
    xy = rng.uniform(0, 1, (24, 2))
    q = 0.005 + 0.004 * (i % 3)
    np.savez(root / "cases" / f"c{i}.npz", xy=xy,
             p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)),
             u=np.sin(xy[:, 0]) * q, v=np.cos(xy[:, 1]) * q)
    entries.append({"id": f"c{i}", "geometry_id": f"g{i % 3}", "path": f"cases/c{i}.npz",
                    "design": {"flow_rate_m3s": q, "rpm": 1450.0 + 800 * (i // 3)}})
(root / "dataset.json").write_text(json.dumps({
    "schema": "pinneapple-open-dataset-v1", "name": "pump-toy", "format": "npz", "coordinates": "xy",
    "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
    "design": ["flow_rate_m3s", "rpm"],
    "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
    "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}))

spec = OpenDatasetSpec.load(root / "dataset.json")
result = run_experiment(spec, architectures=["transolver_lite", "pointnet"],
                        settings=ExperimentSettings(epochs=1, seeds=(0,), n_boot=20, patience=5),
                        out_dir=root / "run")
print(result["table"])
for row in result["rows"]:
    print(f"{row['architecture']:<16} Rel L2 {row['rel_l2_mean']:.4f}  latency {row['latency_ms']:.2f} ms  "
          f"training footprint {row['bytes_training'] / 1e6:.2f} MB  spread {row['pred_spread']:.2g}")
print(sorted(Path(path).name for path in result["paths"].values()))
```

**What to expect.** A markdown leaderboard with `Rel L2`, `R²`, `spread`, `params (M)`, `train (s)`,
`latency (ms)` and `memory (MB)` in one row per architecture, then the same two rows as one line each: with one
epoch and one seed `transolver_lite` sits at Rel L2 0.4547 with a 2.44 MB training footprint and `pointnet` at 0.4677
with 3.46 MB; the per-trial latencies are single-digit milliseconds and move between runs, so they are read as an
order of magnitude, not as a score. The `⚠` marks are the point: both `spread` values are far below 0.05, so both
models are predicting the mean and the Rel L2 is a statement about the data, not a usable model. `sorted(...)` prints
`['config.json', 'leaderboard.md', 'metrics.json', 'report.md']` — the settings and the dataset manifest, every trial
seed by seed, the aggregated table, and the table with a paragraph per row. The `ExperimentalWarning` on import is
expected.

## Where it lives

- `pinneapple_arena/fieldbench/experiment.py` — `ExperimentSettings`, `run_experiment`, `aggregate`, `_table`,
  `_prediction_spread`.
- `pinneapple_arena/fieldbench/memory.py` — `footprint`, `Trial`, `rss_bytes`, `peak_rss_bytes`; the resident-set
  delta is a lower bound on the peak and is named `rss_delta` for that reason.
- `pinneapple_arena/fieldbench/protocol.py` — `run_benchmark`, `FieldDataset`, `subsample_nodes`.
- `pinneapple_arena/fieldbench/library.py` — `resolve`, `catalog_architectures`; a row that cannot be built is
  recorded as unavailable with its reason and does not take the table down.
- Tests: `tests/test_fieldbench_experiment.py`, `tests/test_fieldbench_memory.py`.
