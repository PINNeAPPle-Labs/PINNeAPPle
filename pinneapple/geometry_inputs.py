"""Geometry ingestion with explicit meshing and feature contracts."""

from pathlib import Path

import numpy as np

from .mesh_preprocessing import mesh_edges


def read_mesh(path):
    import meshio

    mesh = meshio.read(path)
    points = np.asarray(mesh.points, dtype=float)
    if points.ndim != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid mesh coordinates")
    blocks = [
        mesh_edges(block.data, n_points=len(points), cell_type=block.type)
        for block in mesh.cells
        if block.type in ("line", "triangle", "quad", "tetra", "hexahedron")
    ]
    if not blocks:
        raise ValueError("No supported linear mesh cells")
    edges = np.unique(np.concatenate(blocks, axis=1).T, axis=0).T
    return points, edges


def mesh_step(path, destination, *, mesh_size, dimension=3):
    """Mesh a STEP solid with Gmsh; units and mesh size must be declared by caller."""
    import gmsh

    if not np.isfinite(mesh_size) or mesh_size <= 0 or dimension not in (2, 3):
        raise ValueError("Invalid meshing configuration")
    if Path(path).suffix.lower() not in (".step", ".stp"):
        raise ValueError("Expected STEP CAD")
    if gmsh.isInitialized():
        raise RuntimeError("Meshing requires an independent Gmsh session")
    gmsh.initialize()
    try:
        gmsh.model.add("surrogate_geometry")
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        if not gmsh.model.getEntities(dimension):
            raise ValueError("CAD has no entities of requested dimension")
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(dimension)
        gmsh.write(str(destination))
    finally:
        gmsh.finalize()
    return Path(destination)


def predict_mesh(model, path, *, feature_builder):
    if model.architecture != "gnn":
        raise ValueError("Mesh inference currently requires GNN")
    points, edges = read_mesh(path)
    features = feature_builder(points, edges)
    applicability = model.applicability(points, edges)
    return {
        "coordinates": points,
        "edges": edges,
        "applicability": applicability,
        "fields": model.predict(features, coordinates=points, edges=edges),
    }
