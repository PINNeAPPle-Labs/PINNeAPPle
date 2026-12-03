# Import and mesh a STEP file

Install the optional Gmsh and meshio packages first. Gmsh may also require system libraries
(e.g. libGLU on Linux). This example creates a unit cube using Gmsh so no input file is needed.
The exact cube provides a surface-area reference; other CAD may have gaps, overlapping faces,
unexpected units or tolerances that need inspection before selecting a mesh size.

~~~python
from pathlib import Path

import gmsh
import numpy as np
from pinneapple_design.geometry.io.step import StepImportConfig, step_to_mesh

path = Path("cube.step")
gmsh.initialize()
try:
    gmsh.model.add("unit cube")
    gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.write(str(path))
finally:
    gmsh.finalize()

mesh = step_to_mesh(path, cfg=StepImportConfig(mesh_size=0.25))
points = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1).sum() / 2
print(f"surface area: {area:.9g}; relative error: {abs(area - 6.0) / 6.0:.3g}")
assert np.isclose(area, 6.0, rtol=1e-6, atol=0.0)
~~~
