# CalculiX: checked native studies

The native CalculiX integration has two entry points for engineers. Neither substitutes a
surrogate, another PDE, or another FEM solver when `ccx` is unavailable. The original
[`calculix_box_reference.md`](calculix_box_reference.md) remains a deliberately restricted
reference for `pp.solve`'s canonical elasticity preset; it does not claim to translate
arbitrary physics specifications. For general engineering studies use these entry points.

## Typed mesh, material, loads and analysis procedure

```python
from pinneapple_simulation.external_solvers.calculix import run_study
from pinneapple_simulation.external_solvers.calculix.study import FEModel, Material, Static
from pinneapple_simulation.external_solvers.mesh_export import export_mesh

model = FEModel.from_box(1.0, 0.2, 0.2, 12, 3, 3, element="C3D8I")
model.material = Material("steel", E=210e9, nu=0.3, density=7850)
root = model.nodes_where(lambda X: X[:, 0] < 1e-9)
end = model.faces_where(lambda C: C[:, 0] > 1.0 - 1e-9)
# Pressure sign follows native CalculiX (negative = outward traction).
result = run_study(model, Static(fix=[(root, (1, 2, 3))], pressure=[(end, -1e6)]),
                   "run/elastic", units="SI", threads=2, timeout=300)
u = result.array("DISP")     # aligned with result.frd.node_ids, shape (N, 3)
sigma = result.array("STRESS")
mesh = result.to_mesh_dataset({"DISP": -1, "STRESS": -1})
export_mesh(mesh, "run/elastic_fields", format="structured_array")  # .npz + metadata
export_mesh(mesh, "run/elastic_fields", format="vtk")               # geometry + fields
```

`FEModel` already accepts supplied node coordinates and connectivity in CalculiX native
ordering, structured boxes, or tetrahedra from the existing Gmsh helpers. `run_study`
reuses its single-material, single-analysis deck generation, with explicit validation
of finite mesh/material data, positive properties, indices, selected exterior faces,
conflicting constraints, load shape, thermal anchors and time increments. Mesh validity,
rigid-body stability and convergence are still the engineer/solver's responsibilities.

| Typed procedure | Parameters passed to CalculiX | Native verification in this PR |
|---|---|---|
| `Static` | Nodal force, prescribed displacement, pressure, gravity; isotropic elastic/plastic materials; native `NLGEOM`/increment settings | Uniaxial tensile stress/displacement and force balance on C3D8/C3D8I; tetra axial load; axial gravity; bilinear hardening with prescribed displacement |
| `Frequency` | Number of requested modes, supports, density | Slender-beam first mode and two displacement mode blocks |
| `Buckle` | Number of requested load factors, supports, reference load/pressure | Euler slender-beam buckling factor |
| `Heat` | Steady conduction: conductivity, temperature, surface flux, film convection, volumetric source | 1D conduction with temperature + film + uniform generation |
| `TransientHeat` | `Heat` controls plus density, specific heat and initial/min/max time increments, period and max increments | Fourier-series reference at two diffusivities and multiple native increments |

`model.material = ThermalMaterial(..., conductivity=k, density=rho, specific_heat=cp)`
adds heat capacity to the material card without replacing existing material handling.
For example:

```python
from pinneapple_simulation.external_solvers.calculix import ThermalMaterial, TransientHeat
model.material = ThermalMaterial(conductivity=50, density=1000, specific_heat=10)
tip = model.nodes_where(lambda X: X[:, 0] > 1.0 - 1e-9)
heating = run_study(model, TransientHeat(temperature=[(root, 300), (tip, 400)], initial=300,
                    initial_increment=0.01, min_increment=0.001, max_increment=0.02, period=1),
                    "run/thermal", units="SI")
frames = [block for block in heating.frd.fields if block.name == "NDTEMP"]
# Every block retains raw abscissa, native dataset ID and PSTEP metadata.
for block in frames:
    t = block.abscissa             # physical time only for this transient analysis
    T = block.aligned(heating.frd.node_ids)
```

`modal_frequencies()` and `buckling_factors()` read the actual final native `.dat`
result table and fail if the expected finite real table is missing; do not assume
that all `DISP` frames are modes (buckling can include a base/preload frame). The FRD
abscissa's physical meaning depends on the analysis, so the generic API retains the
native value rather than falsely labeling all result blocks as time histories.

## Trusted native deck (multi-material and multi-step, other solver keywords)

A native `.inp` deck is the more general API: the library does not rewrite or reduce
it to its single-material model. This permits native step, material, element, contact,
constraint, amplitude and output keywords that typed `FEModel` does not represent.
Solver acceptance is not a claim that the integration validates every native procedure.

```python
from pinneapple_simulation.external_solvers.calculix import NativeCase, run_native_case
case = NativeCase.from_path("plant/bracket.inp", units="SI",
                            companions={"mesh.inc": "plant/mesh.inc"},
                            required_fields=("DISP", "STRESS"))
result = run_native_case(case, "run/bracket", threads=4, timeout=600)
print(result.manifest["solver_version"])
print(result.field("DISP", occurrence=0).pstep)
```

The input deck and explicitly supplied flat ASCII companion files are copied byte-for-byte
into a **new** work directory, preventing stale output reuse; undeclared `INPUT=` / `FILE=`
references, input cycles, nested paths and restart reads are rejected. Use these APIs only
for trusted engineering decks inside an appropriately isolated local worker. Native deck
execution is not a security sandbox, and this bridge does not discover arbitrary files,
restart dependencies or user subroutines. `backend="native"` (the default) requires
`ccx` on PATH or `PINNEAPPLE_CCX`; an explicitly chosen Docker image can be provided with
`backend="docker", image="pinneapple/calculix:local"` (Docker not exercised by this PR).
There is no automatic runtime substitution or authoritative remote licensing claim.

The test suite executes a two-material axial assembly with sparse native node IDs,
an explicit `*INCLUDE`, and two static steps; the loads and native IDs are not translated
away. The supplied native decks may request any ASCII nodal fields understood by the solver.
`required_fields` checks **presence** of requested block names, not a claim that every
requested field is reported at every increment. A successful native result must have
`Job finished`, no fatal native errors/cutback failure, and a complete parseable FRD.
For DAT-only workflows or binary FRD, use a separate native output workflow; this API
requires ASCII FRD nodal results.

## Data, evidence, and limitations

- `run.json` retains declared units, backend, native version (if printed), input and
  artifact SHA-256 digests, result descriptions and run status; `solver.log`, `.inp`,
  `.frd`, `.dat`, `.sta` and other native files remain available. `status="completed"`
  indicates execution/parse success only, never scientific validation.
- `NativeFrd` preserves native node IDs, positions, mixed element codes and connectivity;
  fields retain their exact named components and row IDs. Missing or malformed blocks,
  unknown node IDs, duplicate rows, nonfinite values, unsupported encodings and incomplete
  files fail explicitly. A request for a complete array fails when a field only covers a
  subset; `require_complete=False` explicitly leaves missing values NaN. `ALL` is omitted
  only if the solver announces it as the trailing virtual component but writes one fewer
  value per row. No zero filling, fabricated magnitudes or field-time interpolation.
- `units="SI"` is an explicit user assertion: metres, kg, seconds, Pa and **kelvin**.
  CalculiX is unitless and does not verify the declared unit system. Other consistent
  systems remain in native model units. The common `MeshDataset` exporter requires an
  explicit coordinate scale for non-SI and units of each selected field (it does not
  convert field values). The raw FRD reader retains high-order topology, but the
  current VTK/NPZ `MeshDataset` route rejects high-order elements rather than silently
  linearizing them. Select field occurrences explicitly, and compare only like frames;
  fields from different frequencies/time steps are not synchronized automatically.
- The typed API's supported element families are hexahedra and tetrahedra. Native decks
  can describe more kinds; the current parser's ASCII topology codes are limited to
  ordinary hexahedron/tetrahedron/wedge/triangle/quad/line (linear/quadratic). It retains
  solver-returned IDs including expanded meshes, and does not assert original-model
  index alignment for shell/beam expansions. Complex eigenvalues, arbitrary coupled
  procedures, contact dynamics, other element types, and production field datasets
  have not received new native verification here. Existing dedicated contact studies
  and canonical reference APIs remain unchanged.

Reproduce the tests with the solver environment loaded:

```sh
PYTHONPATH=src UCX_VFS_ENABLE=n python -m pytest -o addopts='' -q \
  tests/pinneapple_simulation/test_calculix_native.py \
  tests/test_calculix_bridge.py \
  tests/pinneapple_solvers/test_calculix_box_reference.py
```

Native checks require `ccx`; tests that don't need it still verify parser and input errors.
The verified native version in this PR was CalculiX 2.20. The validation is against
analytical or manufactured cases, not experimental measurements or the full solver's
capabilities. Use mesh/time refinement, physics checks, uncertainty quantification and
case-specific verification before using resulting fields for training or engineering decisions.
