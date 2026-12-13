- **`pp.dataset` and `pp.report` now resolve**, and both say what this build can actually do rather than
  what the project supports. `pp.dataset.formats()` probes `importlib` for the reader of each of the
  eleven named formats (this build reads ten; `netcdf` has none installed), and `pp.report.formats()`
  names the writer behind each of PDF, HTML, Markdown and JSON — DOCX has no writer here and says so.

- **`pinneapple_physics.result_contract` states what every solver result carries.** The shape they had
  converged on is worth writing down because it is not the obvious one: a `Solution` is a **callable plus
  the problem it solves**, not a dictionary of fields — `predict_fn` is what lets `pp.compare` put a
  finite-element answer and a neural one on the same points. A missing attribute and an empty one are
  reported as different violations.
