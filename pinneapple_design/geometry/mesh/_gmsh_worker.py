"""Private subprocess entry point for native Gmsh."""
import json
import sys
from pathlib import Path

import numpy as np

from pinneapple_design.geometry.core.mesh import MeshData
from pinneapple_design.geometry.mesh.mesher_3d import _mesh_gmsh_3d


def main():
    root = Path(sys.argv[1])
    with np.load(root / "input.npz", allow_pickle=False) as data:
        surface = MeshData(vertices=data["vertices"], faces=data["faces"], normals=None)
    result = _mesh_gmsh_3d(surface, **json.loads((root / "options.json").read_text(encoding="utf-8")))
    if result is not None:
        np.savez(root / "output.npz", vertices=result.vertices, tets=result.tets,
                 surface_faces=result.surface_faces)
        (root / "meta.json").write_text(json.dumps(result.meta), encoding="utf-8")


if __name__ == "__main__":
    main()
