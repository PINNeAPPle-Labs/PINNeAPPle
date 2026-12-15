# 04 — Unified Mesh API

Two things share the word *mesh* and `pp.mesh` binds both, because confusing them silently is how a solver is
handed the wrong object: **`Mesh`** is the container (`pinneapple_core.mesh.Mesh`: points, cells, and the exact P1
operators `gradient`, `integrate`, `interpolate`), and **`generate_mesh`** is the gmsh mesher that writes files
(`pinneapple_design.geometry.mesh.generate`). Beside them sits the other direction — `read`, `write`, `convert`,
`quality`, `check` over `pinneapple_core.mesh_io` — so a mesh that arrives as a file is judged as strictly as one
this library made.

## Template

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

# the container: a 4x4 structured quad mesh on the unit square, and P1 calculus on it
mesh = pp.mesh.Mesh.structured([0.0, 0.0], [1.0, 1.0], [4, 4])
u = mesh.points[:, 0] + 2.0 * mesh.points[:, 1]
print(mesh.n_points, mesh.n_cells, round(mesh.volume, 6))
print(np.round(mesh.gradient(u)[0], 6).tolist(), round(float(mesh.integrate(u)[0]), 6))

# the other direction: write a format, convert it, read it back as the library's own container
folder = Path(tempfile.mkdtemp())
written = pp.mesh.write(mesh, folder / "plate.vtu")
converted = pp.mesh.convert(written, folder / "plate.vtk")
back = pp.mesh.read(converted)
print(type(back).__name__, back.n_points, back.n_cells, pp.mesh.check(back.points, back.cells))

# quality is computed from the connectivity, so an imported mesh is judged as strictly as a generated one
points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1e-14], [5.0, 5.0]])
cells = np.array([[0, 1, 2], [0, 1, 3]])          # the first triangle is a sliver with no area
report = pp.mesh.quality(points, cells)
print(report["degenerate"], report["aspect_max"] > 1e12, report["measure_min"] < 1e-12)
print(pp.mesh.check(points, cells))
```

**What to expect.**

```
25 32 1.0
[[1.0, 2.0]] 1.5
Mesh 25 32 []
1.0 True True
['1 cell(s) have no area: the smallest measure is 5.000e-15']
```

The gradient of `x + 2y` is `(1, 2)` at every node and its integral over the unit square is exactly `1.5` — P1 is
exact for linear data, which is the property the operators are built on. The VTU write pads the plane to `z = 0`
and the reader un-pads it, so a 2-D mesh comes back a `Mesh` and not a surface. `quality` measures a mesh it did
not make: one degenerate cell, an aspect ratio of `1.6e15`, and `check` names the cell with its measure.

`pp.mesh.formats()` is a measurement, not a table of intentions: it looks for each reader with `importlib` and
reports `available` with the package it needs. This build reads all nine named formats (`meshio` is installed).

## Where it lives

- `pinneapple/mesh.py` — the namespace: `Mesh`, `generate_mesh`, `Mesh2D`/`Mesh3D`/`MeshData`, `formats`, `read`,
  `write`, `convert`, `quality`, `check`.
- `pinneapple_core/mesh.py` — `Mesh`, the P1 operators, `boundary_facets`, `locate`, `interpolate`.
- `pinneapple_core/mesh_io.py` — the nine formats, the `_container` disambiguation (a planar mesh is 2-D, triangles
  in space are a surface), `quality`, `check`.
- `pinneapple_design/geometry/mesh/generate.py` — the gmsh mesher: sizing field, local refinement, prism boundary
  layers, SICN and gamma per element.
- Tests: `tests/test_mesh_io.py`, `tests/test_unified_namespaces.py`.
