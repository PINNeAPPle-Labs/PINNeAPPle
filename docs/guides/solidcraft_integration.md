# SolidCraft CAD integration (experimental)

SolidCraft is an optional CAD engine; PINNeAPPle does not install it or access a desktop session.
Install a compatible SolidCraft CLI and the PINNeAPPle MCP extra. Consult the
[upstream tool and command contracts](https://github.com/tangency-labs/solidcraft/blob/main/docs/mcp.md)
for your pinned release. The MCP contract and engine revision can change separately.

## Isolated CAD job

```python
import asyncio
from pathlib import Path
from pinneapple_tools.automation.adapters.solidcraft_recipe import run_recipe

commands = [
    {"command": "sketch.create", "params": {"plane": "XY"}},
    {"command": "sketch.rectangle.two_point", "params": {"p0": [0, 0], "p1": [10, 5]}},
    {"command": "sketch.finish", "params": {}},
    {"command": "solid.extrude", "params": {"distance": 2}},
]
result = asyncio.run(run_recipe(
    Path("cad-job"), commands, expected_volume_mm3=100, expected_bodies=1, visualize=True
))
```

The trusted recipe is submitted atomically in a fresh headless process with an explicitly allowed
output directory. CAD measurements must be complete and closed, and the optional independent
volume and body count check must pass. The evidence records the commands, engine version, measurements,
and SHA-256 digests of SC/STEP and (if requested) GLB/PNG. GLB can be opened in Blender or other glTF
viewers; the PNG is a SolidCraft renderer output, not a Blender screenshot.

The automation registry exposes `solidcraft.recipe`, `solidcraft.mesh`, and `solidcraft.openfoam_geometry`. The latter invokes
the existing PINNeAPPle Gmsh geometry mesher in SI units, rejects unverified STEP provenance,
multiple bodies, inverted elements, missing quality evidence and excessive volume discrepancy.

```python
from pathlib import Path
from pinneapple_tools.automation.adapters.solidcraft_workflow import mesh_recipe

mesh_recipe(Path("cad-job/evidence.json"), Path("mesh-job"), h_m=0.0005)
```

A checked mesh is not solver-ready. Explicitly identify boundary regions, physics, material
properties and units before using the OpenFOAM or CalculiX workflows. No surrogate labels may
be admitted until solver convergence, boundary/conservation checks and an independent physics
reference pass. A volume check alone does not establish a validated simulation or model.

## CAD benchmark and qualification

```bash
python examples/solidcraft/benchmark.py run-50 --runs 50
# e.g. Debian FreeCAD Python bindings, on platforms where freecadcmd does not execute a .py job:
python examples/solidcraft/benchmark.py freecad-50 --backend freecad --runs 50 \
  --freecad-python /usr/bin/python3 --freecad-module-dir /usr/lib/freecad-python3/lib
```

The independent FreeCAD/OCC references cover box, boolean_cut (through-hole), extrusion,
loft (square frustum), sweep (straight circular profile) and multi_body (three disjoint
components). Each must match an analytic volume, have the expected number of closed valid
solids and match after STEP reimport. The multi_body reference is not a test of assembly
mates or contact constraints. The benchmark records failed attempts and independent
elapsed-time observations. Use `--case` to select a reference; box, extrusion and boolean_cut have built-in
recipes based on upstream examples. Loft, sweep and multi_body require a release-specific
trusted `--recipe` JSON list. FreeCAD includes STEP reimport in its timing; do not claim kernel
speedup from these end-to-end timings. Separate constrained assemblies, curved sweeps, CFD/FEM
and model evaluation need additional acceptance specimens and actual native executions.

## Solver and data handoffs

- **OpenFOAM:** the `solidcraft.openfoam_geometry` automation action independently imports the
  verified STEP into FreeCAD/OCC and returns the same named-patch STL/normal/area contract as
  `freecadcmd.export`. Provide explicit `patches` (for example
  `{"inlet":"plane and nx < -0.99", "outlet":"plane and nx > 0.99", "walls":"rest"}`
  for a box flowing along x), then feed its outputs to the existing `openfoam.prepare`,
  `openfoam.mesh`, `openfoam.solve`, `openfoam.post` and acceptance steps. A solver
  step still requires a declared physical problem and approval.
- **CalculiX:** `solidcraft_cae.calculix_model(mesh_evidence, young_pa=..., poisson=...,
  density_kg_m3=...)` verifies the mesh hash and transfers positive linear tetrahedra to the
  existing SI `FEModel`. It deliberately does not invent loads, supports, material values,
  or solve without instructions. Use the native CalculiX `Static`/solver, then
  `pinneapple_veriphysics.surrogate_gates.run_structural_gates` on the aligned result with
  independently declared physical tolerances and reference.
- **Physics AI:** `solidcraft_cae.geometry_bundle(mesh_evidence, output, license=...)` passes
  geometry through the existing PhysicsDataBundle and integrity, units, location and provenance
  gates. Its structured-grid frame gate is marked not applicable. It contains no physical
  targets; training requires actual solver field bundles and geometry-disjoint splits.

The integration is not a validation of SolidCraft or either external solver. Always run the real
engine and inspect the CAD, mesh, solution, physics checks and applicability evidence before use.
