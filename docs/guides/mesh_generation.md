# Unstructured mesh generation

`pinneapple_design.geometry.mesh.generate.generate_mesh` makes a triangle mesh (2-D) or a tetrahedral mesh (3-D)
with gmsh. In 3-D it can add prism layers at the walls. It rates every element and can write the mesh and a 3-D view
of its quality. The Flow node `geometry.unstructured_mesh` calls it. The structured grid of `geometry.mesh` is
unchanged.

```python
from pinneapple_design.geometry.mesh.generate import generate_mesh

out = generate_mesh("cylinder", [0.5, 1.0], h=0.08,
                    boundary_layer={"first_layer": 0.01, "n_layers": 3, "growth": 1.2}, out_dir="mesh")
out["element_counts"], out["sicn_min"], out["volume"]     # {'tetra': 6678, 'wedge': 6066}, 0.017, 0.7810 m3
```

> The numbers above come from the gmsh named in *Measured*, not from the pip wheel. On gmsh 4.15.2 (pip, macOS) this
> exact call can end in the layer-overlap `ValueError` described under *Limits*; `first_layer: 0.005` meshes it there
> (7113 tetrahedra + 5934 wedges, SICN min 0.067).

![Half cut of the cylinder mesh: three prism layers at the walls, tetrahedra inside, coloured by SICN](img/mesh_generation_cylinder.png)

More pictures are in `docs/assets/mesh/`: a box, a sphere, local refinement, 2-D meshes with wall layers, an STL
part, and the SICN histograms with the measured numbers. `python scripts/mesh_generation_gallery.py` makes them all,
this figure included.

## Inputs

| input | meaning |
|---|---|
| `geometry` | One of five primitives or a file. Primitives: `box`, `cylinder`, `sphere`, `rectangle` (2-D), `disk` (2-D). Files: `.stl`, `.step` / `.stp`, `.iges` / `.igs`. |
| `dimensions` | Primitive sizes in m: box `[lx, ly, lz]`, cylinder `[radius, height]` (axis +z), sphere `[radius]`, rectangle `[lx, ly]`, disk `[radius]`. |
| `origin` | Where the primitive goes, in m: the corner of a box or rectangle, the centre of a sphere or disk, the base centre of a cylinder. |
| `h` | Target element size, in m. |
| `scale` | Converts a file's length unit to metres; `1e-3` for millimetres. |
| `refine` | Balls of smaller elements, `[{"center": [x, y, z], "radius": r, "h": h_local}]`. The size grows back to `h` over one radius. |
| `boundary_layer` | `{"first_layer": m, "n_layers": n, "growth": g}`. In 3-D, prisms are extruded inward from the surface. In 2-D, layers of triangles line the boundary. |
| `out_dir` | Where to write the files: `mesh.msh` (gmsh), `mesh.vtu` (ParaView), `quality.glb` and `quality.json`. Nothing is written anywhere else. |
| `max_input_mb` | Largest geometry file accepted, checked before the file is opened. Default: `PINNEAPPLE_MESH_MAX_INPUT_MB`, else 100 MB. |
| `max_elements` | Largest mesh, estimated before meshing. Default 2,000,000. Above it, the error names the smallest acceptable `h`. |

### File inputs

- **STEP / IGES:** read through OpenCASCADE, gmsh's OCC kernel.
- **STL without a boundary layer:** meshed by the existing `mesher_3d.mesh_from_surface`.
- **Open STL:** refused. An STL with open or non-manifold edges raises `ValueError` with the count of each edge kind; the check is `pinneapple_data.cae.quality.surface_checks`.

### Guards

These protect an app that runs the tool on untrusted input.

- **Local files only.** A URL is refused; nothing is downloaded.
- **File size.** A file above `max_input_mb` is refused before it is opened.
- **Mesh size.** The mesh size is estimated before meshing, from the volume or area over h^d with measured densities: 6 tetrahedra per V/h^3 and 2.5 triangles per A/h^2. The estimate also counts the refinement balls and one prism per wall triangle per layer. Files are estimated from their bounding box. The estimate is 1.0 to 1.35 times the count gmsh makes (tested).
- **Missing gmsh.** The error says `pip install gmsh`.

### Fixed settings

- Algorithms: Frontal-Delaunay in 2-D and Delaunay in 3-D.
- One thread, so the element order is deterministic.

## Outputs

The names, types and units are declared in the module's `X_OUTPUTS`, which the Studio reads.

| output | meaning |
|---|---|
| `dim` | 2 or 3. |
| `n_nodes` | Number of nodes. |
| `n_elements` | Number of elements of the mesh's dimension. |
| `element_counts` | Elements per type (for example tetra and wedge). |
| `sicn_min`, `sicn_mean` [-] | gmsh `minSICN`: the signed inverse condition number of the Jacobian. 1 is the ideal element; ≤ 0 is inverted. Below 0.1 the node logs a warning. |
| `gamma_min`, `gamma_mean` [-] | gmsh `gamma`: inscribed / circumscribed radius, normalised to 1 for the ideal element. |
| `aspect_ratio_max`, `aspect_ratio_mean` [-] | Longest / shortest edge of each element, from `pinneapple_data.cae.quality.element_metrics`. |
| `volume` [m3] | Volume of a 3-D mesh; null in 2-D. |
| `area` [m2] | The 2-D area, or the boundary area of a 3-D mesh (faces owned by one element). |
| `h_min`, `h_mean`, `h_max` [m] | Edge lengths. |
| `files` | Paths of the written files. |
| `backend` | How the mesh was made. |

## Repairing a surface

`pinneapple_data.cae.repair` acts on the defects the mesh health report names, and measures the same
`surface_checks` metrics before and after. Each operation returns **a new mesh plus a result** and never touches the
input.

```python
from pinneapple_data.cae import repair_surface, surface_checks

before = surface_checks(mesh)             # open_edges, nonmanifold_edges, inconsistent_orientation_edges,
new, plan = repair_surface(mesh)          # degenerate_faces, duplicate_faces, shells, watertight, enclosed_volume
plan.summary["before"]["open_edges"], plan.summary["after"]["open_edges"]     # 4, 0
plan.no_op                                # True: a clean mesh comes back unchanged and says so
[step.operation for step in plan]         # merge_vertices, drop_degenerate_faces, drop_duplicate_faces,
                                          # orient_consistently, close_holes
```

The order is the pipeline: vertices are welded first because split nodes are what make a surface look open; zero-area
faces go next because they have no normal to orient by; duplicates after that, because a repeated face inflates the
edge count into looking non-manifold; the orientation walk runs on clean topology; holes are closed last, and each
patch inherits the winding the walk settled. The steps can also be called on their own:
`merge_vertices(mesh, tol_relative)`, `drop_degenerate_faces(mesh, rel_area)`, `drop_duplicate_faces(mesh)`,
`orient_consistently(mesh)`, `close_holes(mesh, max_edges)`.

Every result carries `guarantees` (what the operation does, measured), `cannot_fix` (what it does not do, in plain
words) and `regressed` (checks that got worse: a repair that fixed one thing by breaking another is reported as a net
loss, not accepted). The cases that matter:

- **Closing a hole is a convention.** The patch is a fan of triangles, flat and with sharp edges; a curved hole is
  approximated. Loops longer than `max_edges` are left open and counted.
- **Orientation needs a volume.** A closed shell is turned outwards when its enclosed volume comes out negative. An
  open shell has no inside, so its seed face decides for the whole shell.
- **Welding is by distance.** Two parts that touch (a contact pair, a lid on a box) become one part: coincidence is
  not the same as connection.
- **Volume and polyhedral meshes are refused**, with the reason in the result: a distorted finite-volume cell is a
  remeshing decision, not a geometric edit. Repair the surface before meshing it.

## Quality view

The view is `pp.viz.field_view` on the mesh. It has three cell fields: `sicn`, `gamma` and `aspect_ratio`.

- `quality.glb` is the glTF. Fields are stored as vertex attributes `_F0`, `_F1`, `_F2`.
- `quality.json` is its meta, with schema `pinneapple-field-view/v1`.
- Apps open both with `/shared/fieldview3d.js`.

In the Flow, the node shows the view as `ctx.view("scene", {"glb", "meta"})`.

## Flow node `geometry.unstructured_mesh`

- **Input:** `geometry`, optional. With `shape = domain`, it meshes the rectangle or box of the connected `geometry.domain`.
- **Output:** `mesh`, of port type `unstructured_mesh`. It is its own type, so it cannot be wired by mistake into the finite-difference solvers that read the structured grid. The value is `{geometry, summary, files}`.
- **Report:**
  - metrics `n_nodes`, `n_elements`, `sicn_min`, `gamma_min`, `aspect_ratio_max`, `h_*` and the volume or area;
  - tables `quality` (min / mean / max and threshold) and `elements`;
  - the 3-D view;
  - the files as artifacts.
- **Files:** read only from the data folder (`PINNEAPPLE_FLOW_DATA`).

## Measured (gmsh 4.12.1 from Debian, one thread; `tests/test_mesh_generation.py`)

These numbers come from the Debian gmsh used for development. The tests also pass with the pip wheel, gmsh 4.15.2.

| case | h [m] | elements | result |
|---|---|---|---|
| unit box | 0.2 / 0.1 / 0.05 | 734 / 4943 / 37043 | n ~ h^-2.83; SICN min 0.304 / 0.295 / 0.289; volume 1 exactly |
| unit square | 0.2 / 0.1 / 0.05 | 66 / 248 / 944 | n ~ h^-1.92; SICN min 0.904 / 0.884 / 0.866 |
| cylinder r = 0.5, H = 2 | 0.2 / 0.1 / 0.05 | 1033 / 7626 / 58346 | volume error -1.98 % / -0.51 % / -0.12 % (facets inside the circle, ~h^2) |
| sphere r = 0.5 | 0.1 / 0.05 | 2571 / 19514 | volume error -1.44 % / -0.36 % |
| disk r = 0.5 | 0.05 | 755 | area error -0.17 % |
| unit box, 3 layers from 0.01 m | 0.2 | 730 tetra + 1224 prisms | volume 0.999995; shortest edge 0.0100 m; SICN min 0.051 |
| cylinder r = 0.5, H = 1, 3 layers from 0.01 m (figure) | 0.08 | 6678 tetra + 6066 prisms | volume -0.56 %; SICN min 0.017 |
| STL of the unit box | 0.2 | 1217 tetra | volume 1.0, area 6.0 |
| STEP box in mm, `scale = 1e-3` | 0.1 | | volume 0.125 m3, area 1.75 m2 |

## Limits

- **Thin prisms at sharp edges.** Prism layers are extruded along averaged normals. Where the wall turns sharply (the
  rim of a cylinder), the prisms flatten: SICN 0.017 in the figure. Where layers would overlap, gmsh stops, and
  `generate_mesh` raises a `ValueError` asking for a thinner layer or a larger `h`.
- **STL refinement.** `refine` on an STL works only with a boundary layer, because without one the existing
  `mesh_from_surface` meshes it and takes no size field. For local refinement, use STEP / IGES.
- **Linear elements only.** Elements are first order.
- **No named boundary groups.** `generate_mesh` writes no physical groups for inlet, wall and so on. The gate below
  reads them when something else (or a later step) has written them, and can require them.

## The quality gate

The mesher says what it measured; the gate says whether it is good enough, and refuses when it is not.
`pinneapple_simulation.meshing.MeshQualityGate` takes a *report* — one shape, whichever mesher produced it — and
returns a `Decision` with one `Finding` per metric: the value, the thresholds it was compared with, and the verdict.

```python
from pinneapple_design.geometry.mesh.generate import generate_mesh
from pinneapple_simulation.meshing import MeshQualityGate, report_from_gmsh

out = generate_mesh("cylinder", [0.5, 2.0], h=0.2, out_dir="mesh")      # 1053 elements
decision = MeshQualityGate().check(report_from_gmsh(out))
decision.verdict                 # 'pass'
print(decision.explain())
# pass: 2 metric(s) inside the limits
#   [pass] Edge ratio [edge_ratio] = 2.55533  (review > 20)
#   [pass] Element quality (minSICN) [element_quality] = 0.306145  (review < 0.1, fail < 0)
```

| verdict | what it means | what to do |
|---|---|---|
| `pass` | every metric was measured and every one is inside its threshold | run the case |
| `review` | nothing failed, but something is inside the warning band — or a metric a `pass` needs was never measured | read the findings; `require()` does **not** raise |
| `fail` | at least one metric is outside its threshold, or a required boundary tag is missing | `require()` raises `MeshQualityError` carrying every finding |

`require()` is the line a pipeline puts before the solver: it never raises on a `review` (a review is a question for
a person, not a refusal) and always raises on a `fail`. An **empty report is a `review`, never a `pass`** — "nobody
measured it" is not "it is fine", the same rule `mesh_adequacy.verificar` applies with `ok = None`.

A real mesh that comes out at `review` is the boundary-layer cylinder, and it is review for a reason:

```python
out = generate_mesh("cylinder", [0.5, 2.0], h=0.2,
                    boundary_layer={"first_layer": 0.01, "n_layers": 3})   # 1093 tetra + 1734 wedges
MeshQualityGate().check(report_from_gmsh(out)).verdict      # 'review'
# [review] Edge ratio [edge_ratio] = 30.3251  (review > 20)          -- 10 mm prisms next to 200 mm tetrahedra
# [review] Element quality (minSICN) [element_quality] = 0.0622991  (review < 0.1, fail < 0)  -- thin prisms at the rim
```

That is a correct mesh for a boundary layer and a bad one for a finite-element solve; the gate does not decide which
case it is, it says both things and leaves the judgement where it belongs.

### A real fail

The gate is not there for a mesh someone had to corrupt by hand. On gmsh 4.15.2 this call leaves one element with a
negative `minSICN` in a mesh of 7026 tetrahedra and 3956 wedges, and the gate refuses the mesh gmsh itself was happy
with:

```python
out = generate_mesh("cylinder", [0.5, 1.0], h=0.08,
                    boundary_layer={"first_layer": 0.01, "n_layers": 2, "growth": 1.2})
decision = MeshQualityGate().check(report_from_gmsh(out))
decision.verdict                     # 'fail'
decision.explain()
# fail: 1 of 2 metric(s) outside the limit
#   [fail] Element quality (minSICN) [element_quality] = -0.00179462  (review < 0.1, fail < 0)
MeshQualityGate().require(report_from_gmsh(out))     # raises MeshQualityError
```

A negative `minSICN` is an element with the wrong sign: no solver gets a usable answer from it, and nothing else in the
tool reports it as an error — `generate_mesh` returns it successfully.

### Where the limits come from

The thresholds are not new numbers. They are `pinneapple_data.cae.quality.METRICS`, the table that already states
each threshold *and its source*: non-orthogonality 70 / 85° and skewness 4 / 20 from OpenFOAM `checkMesh`, element
skewness 0.9 / 0.98 from a commercial CAE platform meshing guideline, scaled Jacobian 0.2 / 0 from the Verdict library, edge ratio 20
from the common FEA guideline. Two entries are added because that table has nothing for them: gmsh's `minSICN`, whose
threshold is `generate.SICN_WARN` — the same number `generate_mesh` already uses — and checkMesh's failed-check count.
A gate with its own opinion of what "good" is would be worse than no gate: it would let the library disagree with
itself in two places.

`MeshQualityGate(limits={...})` overrides one entry at a time and keeps the rest, and `MeshQualityGate.from_snappy(cfg)`
derives the non-orthogonality and skewness limits **from the `snappyHexMeshDict` the mesh will be built with**, so a
mesh snappy would refuse to write cannot pass the gate afterwards.

### Reports: one per route

| builder | input | what it can measure |
|---|---|---|
| `report_from_gmsh(out)` | the dict `generate_mesh` returns | `element_quality` (minSICN), `edge_ratio`; plus the physical groups of the `.msh` as boundary tags |
| `report_from_checkmesh(log)` | a `checkMesh` log, text or path | non-orthogonality, skewness, aspect ratio, patches, checkMesh's own `Failed N mesh checks` |
| `report_from_mesh(points, cells)` | elements in memory, `{"tetra": ...}` | scaled Jacobian, element skewness, edge ratio, and the watertightness of a volume mesh's boundary or of a shell |

`report_from_checkmesh` keeps checkMesh's verdict instead of overruling it: the three maxima can be inside the gate's
limits while a check the gate does not model failed, and that mesh is still a `fail`.

```python
from pinneapple_simulation.meshing import Geometria, SnappyConfig, report_from_checkmesh

gate = MeshQualityGate.from_snappy(SnappyConfig(geometrias=[Geometria("canal", "canal.stl")]))
decision = gate.require(report_from_checkmesh("caso/log.checkMesh"))   # raises on what snappy would not accept
decision.verdict, decision.mesher                                      # 'pass', 'openfoam-checkmesh'
```

`report_from_mesh` is the one for a mesh that is not on disk yet, and the only one that can answer the watertight
question for a volume mesh: every boundary face has to belong to a closed, manifold surface, so one missing triangle is
a hole the solver leaks through, and it is reported as a `fail` and not as a bad ratio.

`require_tags=("wall", "inlet")` turns boundary tags into a condition: the tags are OpenFOAM patch names (from the
checkMesh patch table) or gmsh physical groups (from the `.msh`, read by `physical_groups`); a case that names a patch
the mesh does not have does not start, and the gate says which name is missing.

## Mesh independence: is the answer still moving?

A clean mesh can still be too coarse for the number it is being used to report. Three meshes are the minimum, and
`mesh_independence` takes the values, classifies what the family did, and states the fine-mesh GCI against **the
tolerance of this quantity** — 5 % is a convention, not a rule.

```python
from pinneapple_simulation.meshing import mesh_independence

study = mesh_independence([
    {"name": "coarse", "cells": 8_000,   "value": 7.62},
    {"name": "medium", "cells": 64_000,  "value": 7.20},
    {"name": "fine",   "cells": 512_000, "value": 7.05},
], tolerance=0.02)
study["classification"]   # 'converged'
study["p"], study["gci"]  # 1.485, 0.0148   -- observed order, fine-mesh GCI
study["recommended"]      # {'name': 'medium', 'cells': 64000, 'error': 0.0093, ...}
```

| classification | what the family did |
|---|---|
| `converged` | monotonic, and the fine-mesh GCI is inside the tolerance |
| `not_converged` | monotonic, but the fine mesh is still outside it: refine once more, or quote the GCI with the number |
| `oscillatory` | the values go up and down: the GCI formula does not apply, and neither does the fine-mesh value |
| `no_asymptotic_range` | the observed order is not positive: the extrapolated value means nothing |
| `indistinguishable` | the two finest meshes agree to within rounding: nothing is left to converge |

The calculation is `pinneapple_analysis.validation.mesh_adequacy.indice_convergencia` — the module this package's own
documentation already pointed the refinement study at — so the meshing path is a consumer of the library's GCI and not
another copy of it. What this adds is the hierarchy (representative
size per mesh, the refinement ratios, each level's relative error against the extrapolated value), the tolerance, and
`recommended`: the **coarsest** mesh whose error is inside it, which is the mesh to run the campaign on.

The ratios come from the plan when there is one, so a study is reproducible from the case it was made from:

```python
from pinneapple_simulation.meshing import estudo_de_refino

plan = estudo_de_refino("caso", niveis=(0, 1, 2), destino="familia")   # three cases, 2x apart; not yet run
plan["razoes"]                                                        # [2.0, 2.0]
study = mesh_independence([{"name": "malha_0", "cells": 1_000, "value": 7.62},
                           {"name": "malha_1", "cells": 8_000, "value": 7.20},
                           {"name": "malha_2", "cells": 64_000, "value": 7.05}],
                          tolerance=0.05, razoes=plan["razoes"])
study["classification"], study["gci"]                                 # 'converged', ...
```

## The manifest: every byte, hashed

A mesh is an artifact, and the question asked of it a year later is "is this the mesh the number came from?".
`build_manifest` answers it with SHA-256 over every input and every output, plus the parameters, the gate's decision,
the refinement hierarchy and a complete `pinneapple_data.provenance` record — the same minimal record every other
artifact in the library carries.

```python
from pinneapple_simulation.meshing import build_manifest, verify_manifest, write_manifest

out = generate_mesh("box.step", h=0.1, out_dir="mesh_out")
report = report_from_gmsh(out)
manifest = build_manifest("unit-box", mesher="gmsh",
                          inputs=["box.step"], outputs=[out["files"]["msh"]],
                          parameters={"geometry": "box.step", "h": 0.1},
                          report=report, decision=MeshQualityGate().check(report))
write_manifest(manifest, "mesh_out/mesh.manifest.json")

manifest["manifest_version"]              # 1
manifest["inputs"][0]["sha256"]           # 'sha256:...' of box.step
manifest["provenance"]["mesh"]            # {'cells': ..., 'sha256': ...}
verify_manifest(manifest)                 # [] -- every file is still the one that was hashed
```

The manifest is versioned (`manifest_version`), and so is its content: `verify_manifest` reports a manifest from a
newer version instead of half-reading it, reports a file that is gone or changed since it was hashed, and reports a
manifest whose own `digest` — the SHA-256 of its canonical bytes — no longer matches its body, which is how an edited
manifest is caught.

## Interface

The API is the interface: there is no `pinneapple mesh` subcommand to keep in step with three signatures. `gmsh` is
needed for `generate_mesh` and for `report_from_gmsh` on a fresh mesh; OpenFOAM (`checkMesh`) is needed to produce the
log that `report_from_checkmesh` reads, but not to read it — the parser is tested on logs committed as fixtures. The
tests are `tests/test_mesh_quality_gate.py`, and the three `checkMesh` logs under `tests/fixtures/mesh/` are real
OpenFOAM v2606 output from a case built with this package's own `Caixa` and `dict_blockmesh`.
