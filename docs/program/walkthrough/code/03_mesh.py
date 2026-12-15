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
