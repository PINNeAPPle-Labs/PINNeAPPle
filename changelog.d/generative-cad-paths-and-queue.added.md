- The generative CAD vocabulary grew the three operations a real part needs and one it could not state: `sweep`
  carries a circular section along a polyline or a helix (a pipe bend, a coil), `loft` joins a stack of circular or
  polygonal sections — ruled or B-spline — and `mate` places a component on another's top face instead of a model
  guessing coordinates, with components built in dependency order and a mate cycle refused by name. Each is measured
  against a closed form: a bent pipe's volume is its centre-line length times the section (1e-6), a coil's uses the
  unrolled helix length (1e-6), a ruled loft is the frustum formula (2e-3). Measurements round to 1e-6 mm so a
  constraint like `bbox_z <= 100` is not refused by OCC's own 2e-7. `docs/guides/generative_cad.md`.
- `pinneapple_design.generative.drawing.spec_from_dxf(path, thickness_mm=...)` turns a DXF into a specification
  without asking a model to read a coordinate: the drawing is measured first (`check_dxf`: contours closed,
  dimensions consistent with the geometry they annotate), its largest closed contour becomes a `prism`, the
  thickness comes from a DIMENSION or from the caller and never from a guess, and the drawing's own size becomes the
  constraint the gate checks the built solid against.
- `pinneapple_design.generative.jobs` queues a generation, because one costs a model call and tens of seconds of
  kernel: `enqueue(requirements, variants=...)` writes a job, `drain()` (or
  `python -m pinneapple_design.generative.jobs`) generates one at a time, `status`/`listing` read the state off the
  disk, `enqueue_variants(job_id, n)` varies an approved specification with no model call, and
  `artifact_path` refuses a name that climbs out of the job directory by resolution rather than by text filtering. A
  job that fails stays `failed` with its reason instead of returning to the queue on its own.
