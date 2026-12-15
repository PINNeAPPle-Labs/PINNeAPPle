# Bringing your own simulations: a dataset description, an architecture table, a filed experiment

Everything in this repository assumes a corpus someone here already read: a module in `pinneapple_data.datasets`
turns it into samples, and the benchmark trains on those. That works for the datasets we ship and not for the case
this page is about — **a person outside the project with a folder of their own CFD runs**. They should not have to
write Python, and we should not have to trust a number that came out of a session nobody kept.

Three pieces solve it, and they are the three sections of this page:

| piece | what it is | where |
|---|---|---|
| **the description** | `dataset.json` — units, fields, design parameters, cases, split — read into the benchmark's samples | `pinneapple_arena.fieldbench.dataset` |
| **the architecture table** | every row with its **source**, including the published architectures **bridged** from the reference operator framework | `pinneapple_arena.fieldbench.library`, `.external` |
| **the experiment** | several architectures, equal wall-clock budget, repeated seeds, filed as config + metrics + leaderboard + report | `pinneapple_arena.fieldbench.experiment` |

```bash
python -m pinneapple_arena.fieldbench architectures
python -m pinneapple_arena.fieldbench validate my-corpus/dataset.json
python -m pinneapple_arena.fieldbench run my-corpus/dataset.json \
    --architectures geotransolver,transolver,pointnet --epochs 60 --seeds 0,1,2 --budget 900 --out runs/mine
```

The three pieces below are the library layer, and this page documents them one by one. If you would rather not compose
them yourself, [`pp.surrogates`](surrogate_factory.md) is the same run behind six calls: `.data(...)`,
`.architectures(...)`, `.training(...)`, `.verification(...)`, `plan()`, `run()`.

## 1. The description

A dataset is a directory and one file. The file says what the arrays are called, what they mean, what varies between
the cases, and which cases may be trained on:

```json
{
 "schema": "pinneapple-open-dataset-v1",
 "name": "centrifugal-pump-2d",
 "description": "steady RANS, 2-D, a commercial multiphysics platform export — five volutes, Q swept at 1450 and 3500 rpm",
 "format": "npz",
 "coordinates": "xy",
 "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
 "design": ["flow_rate_m3s", "rpm"],
 "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
 "cases": [
   {"id": "q005_r1450", "geometry_id": "volute_a", "path": "cases/q005_r1450.npz",
    "design": {"flow_rate_m3s": 0.005, "rpm": 1450}}
 ],
 "splits": {"fractions": [0.7, 0.15, 0.15], "by": "geometry", "seed": 0}
}
```

Four decisions the description is forced to make, each refused rather than guessed when it is missing or wrong:

**Units.** Required for the coordinates and for every field. `"unknown"` is a legal value and is recorded as such —
the point is that the dataset says, not that it is right. A report that cannot say what its error is measured in is
not a report.

**The design vector.** Per case, the same keys on every case, and it must actually vary: a parameter that holds the
same value on every case is refused, because a constant channel is not a design variable and the model learns
nothing from it. This is the piece that makes a study *parametric* — without it a surrogate interpolates the
geometries it was trained on and cannot answer for a design it has not seen.

**The split.** Either explicit case ids per partition, or fractions drawn **by `geometry_id`**. Leakage — one
geometry on both sides, or the same case in two partitions — is an error, not a warning. The manifest records the
sizes so the report can be read knowing them.

**The format.** `npz` (one array file per case: read with `numpy`), `csv` (one table per case, columns named in the
description), `vtk`/`vtu` (through pyvista, when installed). Anything else raises with the list of the formats this
module reads.

`validate` prints the manifest — cases, split sizes, design, units, and a SHA-256 fingerprint of the description and
of every file it points at — or every problem, one per line, and exits 1. The fingerprint is what a result is filed
under: the same fingerprint means the same data.

### When the geometry is a drawing

A parametric family usually arrives as CAD files, not as a table of shape parameters. One extra block puts the shape
in the design vector without anyone tabulating it by hand:

```json
"geometry": {"dxf": "geom/{geometry_id}.dxf"}
```

Each outline is read once (`LINE`, `LWPOLYLINE`, `POLYLINE`, `CIRCLE`, `ARC` — a small dependency-free reader, see
`geometry.py`) and turned into a fixed descriptor: bounding box, perimeter, area, area fraction, compactness, aspect,
centroid, gyration radius, vertex density. Those travel as further channels, named `dxf_<field>`, after the declared
parameters — a geometry the model never saw is a new row of channels, not a new file format.

The block is strict about two things, because a silently partial outline is worse than no outline: the template must
contain `{geometry_id}` (one outline per geometry, not per case), and an entity the reader does not draw — `SPLINE`,
`INSERT`, `ELLIPSE`, 3-D faces — is an error. Annotations (`TEXT`, `DIMENSION`) are not. `python -m
pinneapple_arena.fieldbench geometry outline.dxf` prints the descriptor of a single file, which is the fastest way to
find out whether a CAD export is readable before describing a corpus with it.

## 2. The architecture table

Two sources, one table, and the table never hides which is which:

| name | source | family | for |
|---|---|---|---|
| `geotransolver` | physicsnemo | operator | slice attention with geometry-aware queries (Herde et al., 2025) |
| `transolver_pm` | physicsnemo | operator | their Transolver (Wu et al., ICML 2024) |
| `transolver` | pinneapple | operator | our Transolver — the same paper, our implementation |
| `transolver_lite` | pinneapple | operator | the small slice-attention variant kept for reproduction |
| `transolver_large` | pinneapple | operator | the width the vehicle-aerodynamics benchmark reports (`scale="paper"`) |
| `pointnet`, `pointnet_wide` | pinneapple | point | shared point MLP + global max pool (Qi et al., 2017) |
| `edgeconv` | pinneapple | point | k-NN EdgeConv, graph rebuilt every layer (Wang et al., 2019) |
| `part_pointnet` | pinneapple | point+part | PointNet with a learned embedding per semantic part |
| `crash_solver` | pinneapple | hierarchical | per-part attention → part tokens → interface messages |

The `physicsnemo` rows are **adapters, not ports**: `external.py` imports the real class from the installed package,
instantiates it with the width the chosen scale asks for, and translates the benchmark's batch contract — coordinates
`x` (B, N, 3), the design vector `extra` (B, N, E) broadcast to every node, `thickness`, `mask`, `time` — into the
call that operator expects (`local_embedding`/`local_positions`/`global_embedding` for GeoTransolver,
`fx`/`embedding` for Transolver). Nothing of theirs is copied or renamed, and a row named `geotransolver` is their
`physicsnemo.models.geotransolver.GeoTransolver`.

Why bridge rather than port: a second implementation of the same attention is a second thing to be wrong, and the
published architectures that carry these benchmarks are already maintained, tested and checkpointed upstream. the reference operator framework
is an optional dependency — without it every bridged row reports *why* it cannot build, and the rest of the table
still runs:

```text
geotransolver   physicsnemo  operator  no (the reference operator frameworkUnavailable: GeoTransolver is not importable …)
```

`scale="small"` fits a laptop; `scale="paper"` uses the width the published model reports. Choosing a row is a data
question first: a field on a point cloud takes an operator or a point model, a field organised by semantic parts takes
`part_pointnet` or `crash_solver`.

## 3. The experiment

```python
from pinneapple_arena.fieldbench import ExperimentSettings, OpenDatasetSpec, run_experiment

spec = OpenDatasetSpec.load("my-corpus/dataset.json")
result = run_experiment(spec, architectures=["geotransolver", "transolver", "pointnet"],
                        settings=ExperimentSettings(epochs=60, seeds=(0, 1, 2), budget_seconds=900),
                        out_dir="runs/pump")
print(result["table"])
```

What the run guarantees, and why each one is there:

- **equal budget.** Both an epoch cap and a wall-clock cap. An equal-epoch table compares architectures of different
  cost, which is not a comparison of architectures; `budget_hit` says whether the cap was the binding constraint.
- **repeats.** Each architecture is trained once per seed, and the table reports the mean and the spread. When the
  spread is larger than the gap to the runner-up the report says so instead of announcing a winner, and with a single
  seed it says the number is not a ranking.
- **no test-set selection.** Best weights are chosen on validation; the test split is only ever scored.
- **a number is not a model.** Every row also carries the **spread**: how much the prediction moves next to how much
  the reference moves, the median over cases and channels of `std(predicted) / std(reference)`. Below `0.05` the model
  is predicting a constant — the mean — and the row is flagged `stalled` in `metrics.json`, marked `⚠` in the
  leaderboard and called out under **Warnings** in the report. This is why it is there: a stalled row on an easy field
  reports a *small* relative L2, which is the most misleading number a table like this can carry.
- **a record.** `config.json` (settings, the dataset's manifest with its fingerprint, and what each row is),
  `metrics.json` (every trial, seed by seed, including the per-geometry errors and the spread), `leaderboard.md`,
  `report.md`.
- **a failed row is data.** An architecture that cannot be built is `unavailable` with the reason; one that blows up
  mid-training is `failed` with the exception. Either way it is filed and it does not take the table down.

## A worked example

[examples/open_surrogate_lab](../../examples/open_surrogate_lab/) generates a two-speed, three-volute sweep, describes
it, and runs three architectures — including the the reference operator framework GeoTransolver — in about half a minute. It is the shape
of the workflow; the numbers of a 12-epoch run on 160 points are not a claim about the architectures.

## What this is not

It does not read CAD into a mesh. A DXF gives the outline, and this layer uses it for what an outline can honestly
give — the shape channels of a parametric study — plus boundary points when the field lives on the boundary. It does
not turn a drawing into a volume mesh, and it does not interpolate a CFD solution onto a drawing: the case still has
to arrive as points with values on them, which is what every CFD export already is.

It is not the official score of any benchmark. The FluidsBench leaderboard, its evaluator and its package format are
handled by `pinneapple_arena.fluidsbench`; this layer trains and compares, and the two meet at the model.
