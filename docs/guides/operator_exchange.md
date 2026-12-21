# Exchange physical fields between operators

Use the existing PhysicsDataBundle from pinneapple_data.schema as the inference boundary.
The [native adapters](operator_workflows.md) still handle model-specific calls.
No model weights, solver or equation graph are supplied here.

## PDEformer-2 to Transolver-3

Start with a grid bundle containing float32 axes t, x, y, z in this order.
Keep one time instant and include singleton dimensions. Configure the DAG and the
model for the same physical system and coordinate units as the template.

```python
from pinneapple_tools.physics_workflows.exchange import predict_pdeformer, predict_transolver

pressure = predict_pdeformer(network, dag, grid, outputs={"p": "Pa"})
velocity = predict_transolver(
    model.eval(), pressure,
    coordinates={"x": "m", "y": "m"}, fields={"p": "Pa"},
    outputs={"u": "m/s", "v": "m/s"},
)
```

This example assumes a model trained for columns x, y, p in that order and
outputs u, v. Mapping order defines channel order. Vector inputs expand in
component order. Each output column becomes one scalar field. Grid points use
C order, last axis fastest. The adapter uses raw values. Configure normalization,
units and checkpoints explicitly. The DAG remains a separate input, so supplying a
prediction bundle as a template does not inject its values into an equation.

## CAE solver exchange

For a static nodal solver mesh use pinneapple_data.schema.cae.bundle_from_mesh
with explicit geometry_units and field units. Pass the result to predict_transolver,
then call bundle_to_mesh on the prediction. For another model, use point_features
and prediction_bundle with rows in the same order. Mesh arrays are shared and
should be treated as immutable. Cell fields need an explicit projection first.

Output bundles retain geometry, mesh, physics and a parent digest. Prior verification
does not apply to new fields. Check units, residuals, boundary conditions, conservation
and reference error on the new solution before engineering use. No automatic
remeshing, unit conversion, DAG synthesis or physical validation occurs.

## Common stages for solvers, models and surrogate pipelines

The reusable API lives in pinneapple_data.schema.exchange. Each step takes one
PhysicsDataBundle and returns another. Only declared outputs become fields of
the next step. run_exchange returns the initial bundle and every result for
inspection. Use direct stage calls to avoid retaining intermediate bundles.

For example, given an x,y grid in metres with spacings 1 and 0.5, a unit forcing
field f in inverse square metres, zero Dirichlet boundaries, an eval-mode
single-channel module and a fitted pipeline trained on v to predict w:

```python
import torch
from pinneapple_data.schema.exchange import (
    pipeline_stage, point_stage, run_exchange, solver_stage, torch_predictor,
)
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver

solver = FDMSolver()
solve = solver_stage(
    lambda b: solver.solve(torch.tensor(b["f"]), dx=1., dy=.5),
    source="fdm", fields={"f": "1/m^2"}, axes={"x": "m", "y": "m"}, outputs={"u": "1"},
)
model = point_stage(torch_predictor(module), source="module", coordinates={},
                    fields={"u": "1"}, outputs={"v": "1"})
predict = pipeline_stage(pipeline, source="surrogate", coordinates={},
                         fields={"v": "1"}, outputs={"w": "1"})
initial, solution, features, prediction = run_exchange(domain, solve, model, predict)
```

Use grid_stage for unbatched structured fields, with channel_axis=0 or -1.
Wrap networks requiring a batch axis in a callable that adds and removes it.
solver_stage reads SolverOutput.result by default. Use extract for other formats.
The caller must bind solver-specific arguments, boundary conditions and spacing,
check convergence and retain diagnostics separately. Equal shapes cannot detect
reordered nodes. These stages assume fixed geometry and point ordering. A solver
that remeshes must return its own new bundle through a custom stage.
pipeline_stage checks scalar names and calls predict_array. Domain and verification
checks remain separate. This API does not run training or replace the pipeline state.

## Change meshes and inspect VeriPhysics reports

```python
from pinneapple_data.schema.exchange import run_exchange
from pinneapple_data.schema.transfer import on_mesh

trace = run_exchange(
    solution,
    on_mesh(target, fields={"p": "Pa"}),
    checks={1: {"reference": pressure_reference, "reference_field": "p",
                "tolerances": {"reference": 0.01}}},
)
print(trace.reports[1].render())
```

The target defines sampling points and topology. Pass a reference on those points
in the same order and unit. The source determines interpolation automatically.
Static rectilinear grids use multilinear interpolation. Linear triangles and
tetrahedra use barycentric weights on actual cells. This reference implementation
scans cells against query points and is intended for small meshes. XY and zero-padded
XYZ planar CAE coordinates interoperate. Supply a common coordinate frame and units.
No extrapolation, time interpolation, cell-to-node projection or conservative
remapping is implied. Discontinuities and integral quantities need independent checks.

run_exchange checks input 0 and each output 1..N. Every trace.reports entry is a
VeriPhysics CheckReport bound to the bundle digest. Integrity, units and location
must pass. Frame and provenance are reported by default. To block on provenance,
use checks={1: {"require": ["provenance"]}}. Supplying reference or conserved
automatically requires the corresponding check. Missing required evidence raises
ExchangeRejected with index and report before the next step. Conservation here
measures temporal drift within a bundle, not conservation across mesh transfer.
Unconfigured physics tests are not evidence of accuracy. Direct stage calls
outside run_exchange do not trigger reports.
