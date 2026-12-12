- Relations between parameters in the geometry library (#2075): `pp.geometries.Constraint` documents an admissible
  combination that the single-parameter ranges cannot express (pins that would merge, a suction eye wider than the
  outlet, propellers that hit their neighbour, a heat-source pad that sticks out of the base, a turntable too small for
  its urban block, a flap less deflected than the wing it hangs from). The entry lists them in `info(name)["constraints"]`
  and in `manifest.json`, `register` refuses one that reads a parameter that does not exist or that the entry's own
  defaults break, and `build` evaluates them **before** the builder runs, raising `ValueError` with the constraint
  name, the parameters and the values passed. `GeometrySpec.violations` / `resolve` expose the check without building.
  `Geometry.digest()` is new next to `params_hash`: the quantised body (body names, vertices, faces) hashed, so a
  variation can be quoted and rebuilt in another process. Guide: `docs/guides/geometry_constraints.md`.
