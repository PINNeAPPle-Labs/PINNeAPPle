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
