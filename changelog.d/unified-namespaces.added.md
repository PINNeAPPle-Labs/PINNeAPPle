- **`pp.domain`, `pp.geometry`, `pp.mesh` and `pp.problem`** now resolve. Each is a door onto the
  implementation that already existed — `pinneapple_core.domain.Domain`, `pinneapple_core.geometry`,
  `pinneapple_core.mesh.Mesh` together with the gmsh mesher in `pinneapple_design`, and the thirteen
  models of `pinneapple_core.ontology` — so `isinstance` holds across the two paths and no second
  engine is introduced. `pp.mesh.generate_mesh` returns the per-element quality record beside the
  files. The word "domain" keeps its two meanings apart on purpose: `pp.domain.Domain` is the region
  you mesh, `pp.problem.Domain` is the axes-with-units record of a system.

- `tests/test_public_namespace.py` was failing on `main`: `pp.physics`, `pp.surrogate` and
  `pp.analysis` had been resolving for months while `docs/architecture/public_namespace.md` still
  listed them as missing, so the guard that keeps the map and the code in step was off. Both are
  corrected, and the four namespaces above move from the "not yet" list to the pinned one.
