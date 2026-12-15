# Bring your own simulations

A person outside the project has a folder of CFD runs and wants a surrogate. The question this example answers is
what that person has to write, and what they get back.

What they write is **one JSON file** — units, the fields, the design parameters, the cases, the split — next to their
data. No Python. What they get is a leaderboard over the architectures they picked, with every run filed on disk:
`config.json` (what was read and with which settings), `metrics.json` (every trial, seed by seed), `leaderboard.md`,
and `report.md` that stands on its own.

```bash
python examples/open_surrogate_lab/01_bring_your_own_dataset.py
python -m pinneapple_arena.fieldbench architectures
python -m pinneapple_arena.fieldbench validate path/to/dataset.json
python -m pinneapple_arena.fieldbench run path/to/dataset.json --architectures geotransolver,transolver,pointnet \
    --epochs 60 --seeds 0,1,2 --budget 900 --out runs/mine
```

The corpus in this example is generated, so it runs anywhere and in about half a minute. The same six lines read a
real one.

## The dataset description

```json
{
 "schema": "pinneapple-open-dataset-v1",
 "name": "pump-toy",
 "format": "npz",
 "coordinates": "xy",
 "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
 "design": ["flow_rate_m3s", "rpm"],
 "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
 "cases": [{"id": "c0", "geometry_id": "volute_a", "path": "cases/c0.npz",
            "design": {"flow_rate_m3s": 0.005, "rpm": 1450}}],
 "splits": {"fractions": [0.67, 0.17, 0.16], "by": "geometry", "seed": 0}
}
```

Four things the description is made to be honest about, because a benchmark that guesses is not one:

| | |
|---|---|
| **units** | per coordinates and per field; the literal `"unknown"` is allowed and recorded as such |
| **design** | the operating point, per case, same keys everywhere — this is what makes the study parametric. A parameter that never varies is refused: a constant channel is not a design variable |
| **split** | explicit ids, or fractions drawn **by `geometry_id`**, so two runs of the same shape never land on opposite sides. Leakage is refused, not warned about |
| **format** | `npz` (one array file per case), `csv` (one table per case, columns named), `vtk`/`vtu` through pyvista |

`python -m pinneapple_arena.fieldbench validate dataset.json` prints the manifest — cases, split sizes, design, units,
the fingerprint of the data — or the list of everything wrong with it, and exits 1.

## When the geometry arrives as a drawing

The example also writes three DXF outlines, one per volute, and describes them with one extra line:

```json
"geometry": {"dxf": "geom/{geometry_id}.dxf"}
```

Each outline becomes a fixed descriptor — bounding box, perimeter, area, compactness, aspect, centroid, gyration
radius — that travels in the design vector as `dxf_*` channels, so the shape a simulation ran on reaches the model
without anyone tabulating it by hand. The reader is small and dependency-free (LINE, LWPOLYLINE, POLYLINE, CIRCLE,
ARC) and refuses an outline it cannot draw completely rather than returning half a shape:

```bash
python -m pinneapple_arena.fieldbench geometry geom/volute_a.dxf --points 128
```

## The architectures

`architectures` lists every row with its **source**: `pinneapple` for the models this repository implements,
`physicsnemo` for the published architectures bridged from the GPU vendor's the reference operator framework — used through their class, not
reimplemented. The table says what each one is for and whether it builds on this machine.

```
geotransolver    physicsnemo  operator   slice attention with geometry-aware queries (Herde 2025)
transolver_pm    physicsnemo  operator   their Transolver (Wu, ICML 2024)
transolver       pinneapple   operator   our Transolver, same paper
pointnet         pinneapple   point      shared point MLP + global max pool (Qi 2017)
edgeconv         pinneapple   point      k-NN EdgeConv (Wang 2019)
crash_solver     pinneapple   hierarchical  per-part attention -> part tokens -> interface messages
```

A row that cannot be built — the reference operator framework not installed, a width that does not fit — shows up in the result as
`unavailable` **with the reason**, and never takes the rest of the table down with it.

## What the run guarantees

- **equal budget**: every architecture is trained with the same epoch cap *and* the same wall-clock cap
  (`--budget`), so the table compares cost, not just epochs;
- **repeats**: `--seeds 0,1,2` trains each row three times and reports the mean and the spread. With one seed the
  report says, in words, that the number is not a ranking;
- **no test-set selection**: the best weights are chosen on validation, and the test split is only scored;
- **a record**: the dataset fingerprint, the settings and every trial are written before the table is printed.

The numbers of a 12-epoch run on 160 points are not a claim about these architectures — they are what the file says.

## Where this sits

- the containers, metrics and the trainer: [pinneapple_arena/fieldbench/](../../pinneapple_arena/fieldbench/);
- the description and the readers: [dataset.py](../../pinneapple_arena/fieldbench/dataset.py);
- the architecture table and the the reference operator framework bridge: [library.py](../../pinneapple_arena/fieldbench/library.py),
  [external.py](../../pinneapple_arena/fieldbench/external.py);
- the experiment and the report: [experiment.py](../../pinneapple_arena/fieldbench/experiment.py);
- the guide: [Bringing your own simulations](../../docs/guides/open_surrogate_experiments.md).
