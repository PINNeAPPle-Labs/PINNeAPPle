- The mesh quality gate, the mesh-independence study and the hashed mesh manifest (issue #2024), in
  `pinneapple_simulation.meshing`: **`MeshQualityGate`** takes a report of what a mesher measured and returns a
  `Decision` — `pass` / `review` / `fail`, one `Finding` per metric with the value, the thresholds it was compared
  with and why — and `gate.require(report)` raises `MeshQualityError` on a `fail`, so an invalid mesh never reaches
  the solver. The thresholds are not a new table: they are `pinneapple_data.cae.quality.METRICS` (which states each
  number and its source — OpenFOAM `checkMesh`, a commercial CAE platform, the Verdict library) plus `generate.SICN_WARN` for gmsh's
  `minSICN`, and a test keeps the two in step. A metric nobody measured is *not measured*, never zero: an empty
  report is a `review` and not a pass, `require=` names the metrics a `pass` needs, and `require_tags=` fails a mesh
  that lost a patch the case refers to. Three adapters put a mesher's output in the gate's shape —
  `report_from_gmsh` (the `generate_mesh` dict, with the physical groups of the `.msh` as boundary tags),
  `report_from_checkmesh` (a `checkMesh` log: non-orthogonality, skewness, aspect ratio, patches, and checkMesh's own
  `Failed N mesh checks`, which the gate does not overrule) and `report_from_mesh` (elements in memory, with the
  watertightness of a volume mesh's boundary or of a shell, by the boundary-face closure rather than by trust) — and
  `MeshQualityGate.from_snappy(cfg)` derives the gate from the very `snappyHexMeshDict` the mesh will be built with.
  **`mesh_independence`** classifies a family of meshes (converged / not converged / oscillatory / not in the
  asymptotic range / indistinguishable), reports the GCI from the one `pinneapple_analysis.validation.mesh_adequacy`
  already computes — not a fourth implementation — and says whether it fits *the tolerance of this quantity* (5 % is
  a convention, not a rule), naming the coarsest mesh that stays inside it; it takes the ratios `estudo_de_refino`
  already returns. **`build_manifest`** records every input and output with its SHA-256, the parameters, the gate's
  decision, the refinement hierarchy and a complete `pinneapple_data.provenance` record under a versioned schema
  (`MANIFEST_VERSION`), with `manifest_digest` over its canonical bytes and `verify_manifest` that reports a file
  that is gone or changed, or a manifest from a newer version, rather than half-reading it. The guide is
  `docs/guides/mesh_generation.md`, sections *The quality gate*, *Mesh independence* and *The manifest*: how a caller
  puts a mesh through the gate, what each verdict means, where the limits come from, how the tolerance turns the GCI
  into a decision, and the API examples — every Python block there was executed against gmsh 4.15.2 and a real
  `checkMesh` log, including a real `generate_mesh` output that fails the gate.
