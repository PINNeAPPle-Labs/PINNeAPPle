- **From an operating record to a twin that travels** (#948): `pinneapple_systems.digital_twin.builder`
  (`build_twin`, `TwinPackage`, `Structure`, `STRUCTURES`, `ValidityEnvelope`, `ValidationMetrics`,
  `TwinPrediction`, `load_twin`). `build_twin(data, structure, target, inputs)` splits the record three ways — the
  parameters fit one part, the conformal scores come from a second, and the metrics are measured on a holdout
  neither of them touched — and calibrates a built-in structure (steady-state gain about an operating point,
  multivariable linear by least squares, power law by least squares on the logarithms) or a user `Structure`
  carrying its own `predict`/`fit`, or a bare `f(columns) -> y` used as a fixed model. The holdout reports RMSE,
  median MAPE and R² (a twin below R² 0.9 is built but not published as usable) plus the coverage the conformal
  interval actually achieved; the validity envelope holds each input's calibration range and flags every scenario
  that leaves it, per input and per row, without refusing to answer it. `TwinPackage.save` writes `twin.json` —
  structure, parameters, envelope, metrics and units, no row of the record — which `TwinPackage.load` reads back and
  predicts from point for point identically, and `TwinPackage.as_model()` plugs the package straight into
  `DigitalTwin` as its model for real-time operation, keeping the last prediction so a state callback can act on an
  extrapolated operating point.
