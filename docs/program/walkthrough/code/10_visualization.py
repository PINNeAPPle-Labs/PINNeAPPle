import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_tools.visualization.studio.scene import Scene, Surface, read_gltf
from pinneapple_tools.visualization.studio.web import web_viewer

n = 12
x, y = np.linspace(0.0, 2.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
faces = []
for i in range(n - 1):                                  # a triangulated plate on [0, 2] x [0, 1]
    for j in range(n - 1):
        a = i * n + j
        b, c, d = a + 1, a + n, a + n + 1
        faces += [[a, b, d], [a, d, c]]
field = np.cos(2.5 * X.ravel()) * Y.ravel()

scene = Scene([Surface("plate", vertices, np.asarray(faces, dtype=np.int64), "copper",
                       fields={"pressure": field})])
folder = Path(tempfile.mkdtemp())

page = web_viewer(scene, str(folder), single_file=True, filename="view.html")   # one file, three.js inlined
print(pp.visualize.verify(page, expect={"pressure": "pressure"}).facts["has_three"])

glb = folder / "plate.glb"
glb.write_bytes(scene.to_glb())
check = pp.visualize.verify(glb)
print(check.ok, check.facts["n_vertices"], [sorted(span) for span in check.facts["extent"]])
print([surface.name for surface in read_gltf(str(glb))])       # the library reads its own export back
