- **`pp.mesh.read` / `write` / `convert`: a mesh that arrives as a file.** Nine formats through `meshio` —
  VTU, VTK, `.msh`, CGNS, Exodus, XDMF, STL, OBJ, PLY — with `formats()` measuring the reader with
  `importlib` instead of declaring it. A planar mesh read back is still a `Mesh` and not a surface (VTU pads
  `z = 0`, and the type must not change because a file format insisted).

- **`pp.mesh.quality` / `check`: the judgement on whether a mesh is fit to solve on.** Computed from the
  connectivity rather than asked of gmsh, because a mesh read from a file has no gmsh session behind it. A
  sliver triangle is caught — measure `5e-15`, aspect ratio `1.6e15`, one degenerate cell — along with
  repeated vertices, out-of-range indices and points no cell uses.

- **`pp.dataset.GeometryIdentity` / `VariableMeshDataset`: the geometry as a property of the sample.** A
  bundle carries one mesh and one geometry, which is wrong for the case that dominates real work — hundreds of
  simulations, each on its own CAD. The identity is a digest of the coordinates, rounded so a CAD re-export
  agrees and a millimetre of change does not. It refuses the two ways the association leaks: one name over two
  shapes, and one shape under two names. `geometry_ids()` is exactly the `by=` argument
  `pinneapple_data.leakage.split` wants, so a whole-group split comes out of the data instead of being
  remembered.
