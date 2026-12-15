# The surrogate factory: a folder in, a model and a verdict out

`pp.surrogates` is the high-level way to train a surrogate on simulations that already exist. You say what you have and
what you want; it trains every architecture you name under the same budget, asks the gates on the prediction it files,
and gives back the table, the verdict, the report and the trained model.

```python
import pinneapple as pp

result = (pp.surrogates.SurrogateFactory("pump")
          .data("simulations/")
          .architectures("transolver", "geotransolver")
          .training(epochs=60, seeds=(0, 1), budget_seconds=120)
          .verification(tolerance=0.05)
          .run(out_dir="runs/pump"))

result.verdict                                   # APPROVED / FAILED / NOT ASSESSED
result.dataframe()                               # one row per architecture
print(result.report())                           # markdown: table, per-case error, gates, warnings
result.model("transolver").predict_case("g3_q0") # the field in physical units
```

Measured on the demonstration corpus (six volutes × four flow rates, 60 epochs per row, CPU, four rows): transolver
3.5 % mean relative L2 on the untouched test split, geotransolver (the reference operator framework) 5.8 %, edgeconv 14.7 %, pointnet 38.0 %,
verdict `APPROVED` at a 5 % tolerance — 73 s for the four. The spread is the measurement: global pooling loses where
each point is, so the point rows fall behind on a field that varies across the domain. Numbers move between runs; the
notebook reprints them.

## The six calls

| call | what it decides | what it does when it is wrong |
|---|---|---|
| `SurrogateFactory(name)` | the study's name | also the default folder of the run |
| `.data(path)` | the corpus: a folder with `dataset.json` | reads and validates immediately, so a broken description fails here and not after training |
| `.simulate(...)` | the corpus does not exist yet: geometry, mesh, solver, parameters to vary | records the stage; `plan()` reports it as not implemented on this path, and `run()` raises naming the blockers instead of training on nothing |
| `.architectures(*names)` | one or several rows of `pp.surrogates.catalog()` | unknown names are rejected with the catalogue listed |
| `.training(**knobs)` | epochs, lr, batch size, patience, seeds, budget, scale, device, `n_boot`, `standardize`, `max_nodes` | an unknown knob is rejected with the knobs that exist (`TRAINING_KNOBS`) |
| `.physics(pde=, bcs=)` | the physical standards the result is claimed for | records them with the run and makes the `residual` gate askable — it does **not** add a residual term to the loss on this path |
| `.verification(tolerance=, gates=)` | the accuracy gate and any other gate you want asked | `residual` without `.physics()` is refused; a tolerance outside `(0, 1]` is refused |

`plan()` is the dry run, and it is free:

```python
for stage in study.plan()["stages"]:
    print(stage["stage"], stage["status"], stage["detail"])
study.plan()["ready"]
```

Nothing trains until every stage is ready. `run()` calls the same plan and raises `FactoryError` with the blocker list.

## What "same budget" means

Every row gets the same epochs, the same wall-clock cap, the same number of seeds, the same train/validation/test split
by geometry, and the same node subsample. The test split never repeats a geometry the model trained on, so a row cannot
score by having seen the shape. `seeds=(0, 1, 2)` turns a number into a ranking; with one seed the report says so and
the `rel_l2_std` column is zero by construction, not by quality.

If a prediction collapses towards the mean of the training data — the failure a low error on some fields hides — the row
is flagged `stalled` (`pred_spread < 0.05`), marked with `⚠` in the leaderboard and named under **Warnings** in the
report.

## The verdict is the gates', not the score's

`verify_saved_run` (in `pinneapple_arena.fieldbench.verify`) writes a VeriPhysics prediction next to the run and asks the
gates on the saved artifact. `result.verdict` is `APPROVED` only when every requested gate passed; a gate that was not
asked never counts as passed, and a run with no gate asked is `NOT ASSESSED`. The accuracy gate is the relative L2
against the reference, bounded by `tolerance`.

## The data contract, in one table

```
simulations/
  dataset.json
  cases/<id>.npz | .csv | .vtk
  geom/<geometry>.dxf        # optional
```

| key | meaning |
|---|---|
| `fields` | output name → key in the file (or column in the CSV) |
| `units` | the unit of every field and of the coordinates; `"unknown"` when the export does not say |
| `design` | the parameters in the order the model reads them |
| `cases` | `{id, geometry_id, path, design{...}}` |
| `splits` | `{fractions, by: "geometry", seed}` or explicit lists |
| `geometry` | `{"dxf": "geom/{geometry_id}.dxf"}` — the outline becomes part of the design vector |

Validate a folder before training anything:

```bash
python -m pinneapple_arena.fieldbench validate simulations/
```

Full reference: [open surrogate experiments](open_surrogate_experiments.md) and
[the Colab notebook](colab_notebooks.md) that writes one from scratch.

## After the run

`StudyResult` carries the table (`rows`, `summary()`, `dataframe()`), the trials with per-case errors, the paths of the
artifacts, the manifest with the data fingerprint, and the models when they were kept.

`result.model(name=None)` gives the trained model of the first row (or of the named one) as a `FieldPredictor`:

```python
model.predict_case("g3_q0")                                         # (points, fields)
model.predict_points(points, case="g3_q0")                          # (n, fields)
model.predict_geometry("geom/volute_d.dxf", design_dict, points)    # a shape it never saw
```

`predict_geometry` reads the DXF the same way the corpus was read, so a new drawing is a new row of shape channels — not
a new file format and not a retraining requirement.

`result.write(folder)` puts `report.md` and `study.json` on disk. `result.report()` returns the same markdown, with the
table, the error per geometry, the gates, the warnings and one sentence on whether the run can conclude.

## The field in 3-D

The prediction is a point cloud with values, so it draws itself: a relief surface per case, simulation and surrogate on
one colour scale, and the difference beside them. For the interactive view — the one the aircraft and CFD cases use —
the surfaces go into `Scene` and out through `pp.viz.web_viewer`, one self-contained HTML page with three.js vendored
(no server, no internet):

```python
from pinneapple_tools.visualization.studio import Scene, Surface

scene = Scene([Surface(name="simulation", vertices=V_ref, faces=tri.triangles,
                       fields={"pressure [Pa]": truth}),
               Surface(name="surrogate", vertices=V_pred, faces=tri.triangles,
                       fields={"pressure [Pa]": pred})],
              axes="z_up", title="pump — pressure [Pa]")
pp.viz.web_viewer(scene, "viewer/", single_file=True)      # viewer/index.html
```

`Surface.fields` is one value per vertex; a field name that appears on two surfaces shares one colour range, which is
what makes the side-by-side comparison honest. Notebook 08 runs both views.

## When there is no data yet

The factory's simulation stage is recorded but not run here:

```python
study = (pp.surrogates.SurrogateFactory("if-you-have-no-data")
         .simulate(geometry="rotor.dxf", solver="openfoam", parameters={"rpm": [1000, 1450, 2000]}, cases=6)
         .architectures("transolver"))
study.plan()["blockers"]
# ['running the simulations needs a solver wired to this factory: the config-driven pipeline ...']
```

The geometry → mesh → solver path belongs to the config-driven pipeline (`pp.pipeline`,
`pinneapple_pipeline.SurrogatePipeline`), which already owns problem, physics, boundary conditions, geometry, solver,
data, architecture, training, loss, verification, export and deployment as configuration. The intended composition is:
run the cases there, then hand the folder to `.data()`. `pp.pipeline` and `pp.surrogates` are two front doors onto the
same fieldbench core — the first one starts from a physical problem, the second one from a folder of results.

## The catalogue

```python
pp.surrogates.catalog()   # name, source, family, available, uses_extra, best_for
```

`source` is `pinneapple`, `physicsnemo` (used from there through the bridge instead of reimplemented) or `noether`
(reached through the imported operator framework). `available` says whether the row can run here; the factory refuses a row that cannot. For
the reference operator framework, the PyPI distribution is **`nvidia-physicsnemo`**.

## See also

- [Colab notebooks](colab_notebooks.md) — notebook 08 is this page, executed.
- [An AirfRANS submission end to end](airfrans_fluidsbench.md) — the same table, on a public benchmark.
- [Spectral fidelity](spectral_fidelity.md) — what relative L2 does not see.
- [The front door: six functions](front_door.md) — the higher-level entry points, of which this is the modelling one.
