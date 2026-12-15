# STEP files as exact B-rep: import, meshing, surface quality, bake

`pinneapple_design.geometry.brep` keeps a STEP part **exact** for as long as possible:
1. read every body at its real size;
2. mesh it at a chosen quality;
3. check its surfaces;
4. bake it to a plain mesh for 3-D printing, CFD/FEM or PINN boundary sampling.

The plan is in issue #1114. This guide grows with each part.

The exact kernel is **SMLib** (the GPU vendor, Apache-2.0), used through **smlibpy** (MIT):

```bash
pip install "pinneapple[brep]"
```

Without it, `pinneapple_design.geometry.io.step.step_to_mesh` still turns a STEP file into a mesh with gmsh, but
not into exact bodies.

The workflow is the one the Blender add-on [BlenderSTEP](https://github.com/cekuhnen/BlenderSTEP) shows inside
Blender: import, mesh, verify, bake. BlenderSTEP is GPL-3.0, so PINNeAPPle implements the workflow on its own
and copies no code from it.

## 1. Import (#1115)

```python
from pinneapple_design.geometry.brep import read_step

bodies = read_step("bracket.step")          # one CadBody per solid or shell, in metres
b = bodies[0]
b.volume_m3, b.area_m2, b.size_m             # exact, from the kernel
b.face_counts()                              # {'plane': 6, 'cylinder': 4}
b.faces[6].params                            # {'radius_m': 0.004, 'axis_origin_m': [...], 'axis_direction': [...]}
b.summary()                                  # JSON-ready
```

What `read_step` does:
- It reads AP203, AP214 and AP242 B-rep data.
- It applies assembly placements and keeps body names.
- It heals invalid bodies; valid ones are left alone.
- The kernel works in millimetres, and `read_step` converts everything to metres.

Each face carries its surface type and parameters:

| Surface | Parameters |
|---|---|
| plane | origin and normal |
| cylinder, sphere | axis and radius |
| cone | axis, reference radius and half-angle |
| torus | axis, major and minor radii |

Free-form faces (B-spline / NURBS) keep the kernel's type name.

`write_step(shapes_or_bodies, path, unit="mm")` writes exact STEP AP214. The tests use it to generate their parts,
so no third-party CAD file is stored.

**Checked** (`tests/test_brep_step.py`; parts written to STEP and read back):

| Part | Check |
|---|---|
| Plate 80 × 50 × 6 mm with four Ø 8 mm holes | volume and area against the closed form within 1e-9; 6 planes and 4 cylinders; hole radius and axis exact |
| Sphere, frustum, torus | volume and area against the closed forms within 1e-6; cone half-angle atan((R − r)/h); torus radii |
| Block with four vertical fillets, r = 5 mm | V = (ab − (4 − π)r²)h and the matching area, within 1e-9 |
| The same part written in mm and in inch | the same body in metres, within 1e-9 |
| Two named bodies in one file | names and volumes kept |
| A loft from a square to a circle | reported with a free-form face type |

## 2. Meshing (#1116)

```python
from pinneapple_design.geometry.brep import tessellate

m = tessellate(b, quality="normal", mesher="auto")     # TessMesh in metres
m.vertices, m.triangles, m.face_id                       # a body face index per triangle
m.is_watertight(), m.euler_characteristic(), m.report()
```

**Quality presets.** Each sets a chordal deviation, as a fraction of the body's bounding-box diagonal D, and the
largest angle between neighbouring normals on curved faces:

| Preset | Chordal deviation | Angle |
|---|---|---|
| draft | 2e-3 D | 30° |
| normal | 5e-4 D | 15° |
| fine | 1e-4 D | 7.5° |

**Meshers:**
- **`fast`** handles bodies made of planes, cylinders, cones and spheres whose curved faces are bands between
  coaxial full circles, or whole spheres. Typical cases are plates with holes, bosses, tubes and turned parts.
  - Every edge is sampled once and shared by the two faces on its sides, so the mesh is watertight by
    construction.
  - A circle of radius r gets n = ⌈π / arccos(1 − tol/r)⌉ segments (and at least 360°/angle), so its sagitta
    r(1 − cos(π/n)) stays within the tolerance.
  - Planar faces, holes included, are triangulated with earcut. Bands are strips between their two rings.
  - Earcut leaves zero-area triangles where ring points are collinear, such as the tops of holes in a row.
    Lawson edge flips (max-min angle) remove them without moving a vertex or a boundary edge.
- **`kernel`** uses the exact kernel's tessellation of the whole body and works for any surface. A triangle's face
  is the one its three vertices share in the per-face meshes at the same tolerance. Where that leaves more than one
  face, the kernel's exact distance from the centroid decides.
- **`auto`** uses `fast` when every face qualifies, and otherwise `kernel` for the whole body: mixing the two
  would leave cracks where their edge samplings differ. `fallback_faces` and `reason` say why.

**Measured** on a 200 × 100 × 5 mm plate with 50 holes of Ø 6 mm on an evenly spaced 10 × 5 grid. Every mesh is
watertight, with Euler characteristic −98 = 2 − 2·50, and has no self-intersection. The chordal error is
`mesh_quality` against the exact faces (section 4), as a fraction of the preset's tolerance. Times are medians of
three runs on a 4-core cloud container:

| Quality | Mesher | Triangles | Volume error | Chordal error / tolerance | Time |
|---|---|---|---|---|---|
| draft | fast | 2 652 | 3.3e-3 | 0.23 | 0.30 s |
| draft | kernel | 3 412 | 1.9e-3 | 0.14 | 0.74 s |
| normal | fast | 5 052 | 8.5e-4 | 0.23 | 0.34 s |
| normal | kernel | 6 612 | 4.9e-4 | 0.14 | 1.96 s |
| fine | fast | 9 852 | 2.2e-4 | 0.29 | 0.45 s |
| fine | kernel | 13 012 | 1.2e-4 | 0.18 | 5.34 s |

**Checked** in `tests/test_brep_tessellate.py`:
- the sagitta and angle bounds of `circle_segments`;
- the chord error of every hole edge within the preset tolerance, for all three presets;
- watertightness and genus for both meshers;
- volume convergence with quality on a tube;
- cone and sphere through the fast mesher, with the sphere's vertices exactly on the sphere;
- the fallback to the kernel on a torus, with its reason;
- kernel face IDs whose areas add up to the exact face areas;
- no zero-area triangle on a plate whose holes line up, for both meshers, and every triangle labelled with a plane
  lying in that plane.

## 3. Surface quality (#1117)

```python
from pinneapple_design.geometry.brep import diagnostics as D

m = D.refine(tessellate(b, "normal"))          # denser mesh, same face ids (planes have corner vertices only)
c = D.exact_curvature(b, m)                    # k1, k2, K [1/m^2], H [1/m], outward normals, from the exact surface
d = D.discrete_curvature(m)                    # K and H from the triangles alone
edges = D.edge_continuity(b)                   # per edge: level G0/G1/G2, gap, angle, curvature jump
z = D.zebra(m, c["normal"], n_stripes=16)
h = D.highlight_lines(m, c["normal"])
D.render(m, c["H"], "mean_curvature.png", colorbar="H [1/m]")
```

What each one measures:
- **Exact curvature.** The kernel evaluates the surface derivatives of the face each vertex lies on. Curvature is
  positive where the surface bends away from its outward normal (a ball seen from outside) and negative in a bore.
- **Discrete curvature.** The angle deficit gives K and the cotangent Laplacian gives H. Where it departs from the
  exact value, the mesh is too coarse for the shape. Sharp edges show up as large values, as expected of a discrete
  estimate there.
- **Edge continuity.**
  - G0: the faces meet at an angle.
  - G1: they are tangent.
  - G2: they are curvature continuous too.
  - The tolerances are the kernel's defaults: 0.5° and a 1 % relative curvature jump.
- **Zebra.** It reflects a cylinder of black and white stripes around the part, seen from an eye point. The stripes
  run smoothly across G2 joins, kink at G1 and break at G0.
- **Highlight lines** (Beier & Chen, 1994). They are lit where the line along a surface normal passes near one of a
  set of parallel straight light lines, so they bend where the surface does.
- **`render`.** It draws any per-vertex value to a PNG: an orthographic view, back faces culled, triangles painted
  back to front.

**Checked** in `tests/test_brep_diagnostics.py`:

| Case | Check |
|---|---|
| Sphere, R = 10 mm | exact K = 1/R² and H = 1/R within 1e-9; outward normals; discrete K and H within 1 % |
| Cylinder, r = 5 mm | H = 1/(2r), K = 0 on the side; zero on the caps |
| Torus, 20 / 5 mm | K and H against the closed forms at every vertex within 1e-6; K < 0 inside, > 0 outside |
| Block, sharp / filleted r = 5 mm / `continuity=2` | 12 G0 / 16 G0 + 8 G1 / 16 G0 + 8 G2; G1 jump in curvature 1/r = 200 1/m |
| `refine` | watertight, same Euler characteristic and face areas, edges below the limit |
| Highlight lines on a plane parallel to the light plane | straight: the value depends on one coordinate only |
| Zebra on a plane seen from far away | one uniform value; on a sphere, both stripe colours |

## 4. Bake (#1118)

```python
from pinneapple_design.geometry.brep import bake, mesh_quality, to_meshdata, volume_mesh

bake(bodies, "part.stl", quality="fine")                 # binary STL in mm
bake(bodies, "part.glb", colors=[c["H"], None])          # glTF, metres, a diagnostic as vertex colours
bake(bodies, "part.usda")                                # USD text; .usd / .usdc need usd-core
md = to_meshdata(b, quality="fine")                      # MeshData: PINN boundary sampling, the immersed solvers
volume_mesh(b, h=2e-3, out_dir="mesh")                   # gmsh tetrahedra through generate_mesh
mesh_quality(tessellate(b, "normal"), b)                 # the report below
```

**Formats.**

| Format | Body names | Colours | Unit |
|---|---|---|---|
| `.stl` (binary) | in the header | no | mm by default |
| `.obj` | `o` objects | vertex colours | mm by default |
| `.glb`, `.gltf` | nodes and meshes | `COLOR_0` | metres (glTF requires it) |
| `.usda` | `Mesh` prims under `/World` | `displayColor` | `metersPerUnit` recorded; metres by default |
| `.usd`, `.usdc` | as `.usda` | as `.usda` | as `.usda`; needs `usd-core` |

`unit=` picks `m`, `mm`, `cm` or `inch` where the format allows it. Colours are per-vertex scalars, mapped with
viridis, or RGB rows.

**`mesh_quality(mesh, body)`** reports:
- watertightness and Euler characteristic;
- self-intersecting triangle pairs, found by sweep and prune over bounding boxes, then a segment–triangle test;
- the smallest angle and the edge aspect ratio;
- with the body:
  - the chordal error, the largest distance from triangle centroids and edge midpoints to the exact face each
    triangle belongs to, also as a fraction of the preset's tolerance;
  - the volume and area errors against the kernel's exact values.

The report found two faults in the meshers of section 2, both fixed here:
- the fast mesher left zero-area triangles across collinear hole tops;
- the kernel mesher labelled one long thin triangle of a plate with the hole its centroid was next to, which showed
  as a chordal error of 297× the tolerance.

**Checked** in `tests/test_brep_bake.py`:
- STL, OBJ, GLB and glTF read back with trimesh: the same triangle and vertex counts, and the volume within 1e-6.
- `.usda` and `.usdc` read back with `pxr`: names, `metersPerUnit`, and the volume within float32.
- Names, vertex colours, inch units and the refused combinations, such as colours in STL or mm in glTF.
- The baked volume converges to the exact one with quality, to within 2e-3 at fine.
- `MeshData` has the triangles, the face normals and the exact bounding box.
- The quality report on the 50-hole plate, for both meshers:
  - watertight, genus 50, no self-intersection, no zero angle;
  - chordal error within 1.05× the tolerance;
  - volume and area within 2e-3.
- Two overlapping spheres are reported as intersecting; one sphere is not.
- A STEP sphere, baked to STL and solved with the immersed heat solver (uniform generation with convection), matches
  the closed form (Incropera 3.5) within 3e-3 in L2, as the icosphere in `tests/test_immersed.py` does.
- A plate with a hole meshed into tetrahedra by gmsh has its volume within 2 %. This test is skipped where gmsh
  cannot load.

## 5. Blender (#1119)

`pinneapple_blender/step_extension` is a Blender extension (Blender 4.2 and later) that puts this workflow in a
**PINNeAPPle** tab of the 3-D viewport sidebar. It is a thin `bpy` layer over this library and was written from
scratch: no code from BlenderSTEP is used.

```bash
python -m pinneapple_blender.step_extension.build --out dist --wheels   # dist/pinneapple_step-<version>.zip
blender --command extension install-file -r user_default dist/pinneapple_step-<version>.zip
```

What the build puts in the zip:
- A copy of `pinneapple_design.geometry.brep`, so Blender needs no PINNeAPPle install.
- With `--wheels`, smlibpy, mapbox-earcut and scipy for Linux, Windows and macOS (arm64 and x64). They are listed in
  the manifest, and Blender installs the ones for its platform. Blender bundles numpy. The zip is large, mostly
  because of the four scipy wheels.
- Without `--wheels`, the extension uses whatever the Python in Blender can import.

| Panel item | What it does |
|---|---|
| Import STEP (also File > Import) | One object per body at its real size, in metres. The STEP path and body index are kept on the object, so the exact body can be re-read for re-meshing. |
| Mesher, Quality, Re-mesh | `tessellate` on the selected objects. When the fast mesher refuses a body, Re-mesh reports a warning and leaves it as it was. |
| Quality report | `mesh_quality` against the exact body, shown as a report and stored on the object. |
| Diagnostic shading | Mean or Gaussian curvature, the mesh curvature error, zebra (from the viewport's eye) or highlight lines. Values come from section 3 and are written as a colour attribute shown by an emission material. "Refine" splits triangles first, so planar faces get vertices to colour. |
| Zebra material | Real time: the stripe index is the azimuth of the reflection vector (Texture Coordinate > Reflection), so the stripes move with the view. |
| Stripe environment | A world of horizontal light bands, for highlight lines on glossy materials in Material Preview. |
| Bake to mesh | `bake` to GLB, OBJ, STL or USDA, with the object names and, optionally, the diagnostic colours. |
| Send to PINNeAPPle | `MeshData` arrays (vertices, faces, normals, face ids) as `.npz`, plus a `.json` summary, one file per object. |

**Checked** in `tests/test_blender_step_extension.py`:
- The manifest has the extension format's keys and the package version.
- `core` and `build` import without Blender.
- The colour maps behave as specified.
- On a sphere, the diagnostic gives mean curvature H = 1/R exactly, and the exported `.npz` loads as `MeshData`.
- The built zip holds a byte-for-byte copy of the library's `brep`.
- **Every operator is run in Blender**, in a Python with `bpy`: either this one, or the one `PINNEAPPLE_BPY_PYTHON`
  names; the test is skipped otherwise.
  - The test installs the built zip into a throw-away user folder, with no PINNeAPPle on the path.
  - It imports a generated STEP with a plate and a torus, at their real sizes; the torus falls back to the kernel
    mesher.
  - It re-meshes at fine, which gives more triangles.
  - The quality report must be watertight, have no self-intersection, and keep the chordal error within 1.05× the
    tolerance.
  - It checks all five diagnostics; the torus's largest H matches (R + 2r)/(2r(R + r)) = 120 1/m.
  - It applies the zebra material and the stripe world.
  - It bakes to all four formats, keeping the object names.
  - It sends the `MeshData` files, and their face counts match.
  - It passes on Blender 5.0.1 (the `bpy` module).

## 6. One call for the apps (#1120)

```python
from pinneapple_design.geometry.brep.study import step_study

r = step_study("bracket.step", quality="normal", bake_formats=("stl",), out_dir="out")
```

`step_study` reads the file, refusing files above `max_input_mb` (100 MB by default) before reading them. It then
studies every body and returns a plain-JSON report. For each body, the report gives:
- size, volume and area;
- face types;
- the `mesh_quality` report;
- edges per continuity level;
- the ranges of H and K.

With `out_dir`, it writes these files per body `k`:
- `body_<k>.glb` and `body_<k>.json`: a field view in the format of the apps' 3-D viewer
  (`pinneapple-field-view/v1`). It carries H, K, zebra and highlight lines per vertex on a refined mesh, and the
  G0, G1 and G2 edges as markers.
- `body_<k>.npz`: the `MeshData` arrays.

It also writes one baked file per format, for all bodies together.

This is the function the engineering app runs on an uploaded STEP file. The app shows the field views, and the
`.npz` files are the boundary to hand to a CFD/FEM or PINN study.

**Checked** in `tests/test_brep_study.py`. The test file has a block with G2 vertical fillets and a bore of
r = 6 mm, plus a torus. The report and files must show:

| Check | Expected |
|---|---|
| Edge levels of the block | 18 G0 and 8 G2 |
| Bore | H = −1/(2r) = −83.3 1/m |
| Torus | largest H = 120 1/m |
| Every body's mesh | watertight; chordal error ≤ 1.05× the tolerance |
| Field views | the schema, the four fields and the edge markers |
| `.npz` | loads as `MeshData` |
| OBJ bake | carries both body names |

The test also checks that nothing is written without `out_dir`, and that other file types and files over the size
limit are refused.
