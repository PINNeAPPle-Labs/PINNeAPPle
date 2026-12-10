- **`pp.surrogates`: the surrogate factory.** One object and six calls turn a folder of existing simulations into a
  trained model, a verdict and a report:

  ```python
  import pinneapple as pp

  result = (pp.surrogates.SurrogateFactory("pump")
            .data("simulations/")
            .architectures("transolver", "geotransolver")
            .training(epochs=60, seeds=(0, 1), budget_seconds=120)
            .verification(tolerance=0.05)
            .run(out_dir="runs/pump"))

  result.verdict                     # APPROVED / FAILED / NOT ASSESSED
  result.report()                    # table, error per unseen geometry, gates, warnings
  result.model().predict_case("g3_q0")
  ```

  `plan()` is the dry run: the stages in order, and the blockers, before anything trains. Unknown architectures, unknown
  training knobs, a `residual` gate with no `.physics()` declared, and a tolerance outside `(0, 1]` are refused at build
  time with the options that exist; a `run()` with no corpus raises with the blockers instead of training on nothing.
  `.simulate(geometry=..., mesh=..., solver=..., parameters=...)` records the geometry → mesh → solver stage and reports
  it as not implemented on this path — that stage belongs to `pp.pipeline`, and the plan says so rather than pretending.
- `StudyResult.model(name=None)` returns a `FieldPredictor` that answers for a case of the corpus, for arbitrary points,
  and for a **shape it never saw** given its DXF (`predict_geometry`), in physical units.
- `pp.surrogates.catalog()` is the architecture table as data: name, source (`pinneapple`, `physicsnemo`, `noether`),
  family, whether it builds here, and whether it reads the design vector.
