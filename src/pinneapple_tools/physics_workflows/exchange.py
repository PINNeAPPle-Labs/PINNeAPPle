"""Inference exchange on PhysicsDataBundle. No implicit interpolation or unit conversion."""
import numpy as np

from pinneapple_data.schema import Field, PhysicsDataBundle

from .operators import mesh_forward, pdeformer_grid


def _finite(values):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected nonempty finite real data")
    return a


def _layout(bundle):
    mesh = bundle.manifest.mesh
    if mesh.kind == "grid":
        axes = [_finite(bundle.axis_array(a.name)) for a in mesh.axes]
        if any(a.ndim != 1 for a in axes):
            raise ValueError("Expected coordinate vectors")
        return tuple(map(len, axes)), axes
    if mesh.kind == "unstructured" and mesh.nodes is not None and not mesh.axes:
        nodes = _finite(bundle.array(mesh.nodes.key))
        if nodes.ndim != 2 or nodes.shape != mesh.nodes.shape:
            raise ValueError("Invalid node matrix")
        return (len(nodes),), [nodes[:, i] for i in range(nodes.shape[1])]
    raise ValueError("Expected a Cartesian grid or a static nodal mesh")


def point_features(bundle: PhysicsDataBundle, *, coordinates, fields):
    """Ordered mappings of coordinate/field names to expected units. Coordinates come first."""
    shape, vectors = _layout(bundle)
    mesh = bundle.manifest.mesh
    grid = mesh.kind == "grid"
    names = mesh.axis_names if grid else list("xyz"[:len(vectors)])
    columns = []
    for name, unit in coordinates.items():
        i = names.index(name)
        actual = mesh.axis(name).unit if grid else bundle.manifest.geometry.units
        if unit != actual or unit == "unknown":
            raise ValueError(f"Coordinate unit mismatch for {name}")
        v = vectors[i]
        if grid:
            dims = [1] * len(shape)
            dims[i] = len(v)
            v = np.broadcast_to(v.reshape(dims), shape)
        columns.append(v.ravel())
    for name, unit in fields.items():
        spec = bundle.manifest.fields.get(name)
        if spec.location != "nodal" or spec.unit != unit or unit == "unknown":
            raise ValueError(f"Expected nodal {name} in {unit}")
        if grid and list(spec.axes) != names:
            raise ValueError(f"Axis order mismatch for {name}")
        values = _finite(bundle.field_array(name))
        expected = shape + ((len(spec.components),) if spec.components else ())
        if values.shape != expected:
            raise ValueError(f"Shape mismatch for {name}")
        columns.extend(values.reshape(-1, len(spec.components) or 1).T)
    if not columns:
        raise ValueError("No input channels selected")
    return np.column_stack(columns)


def prediction_bundle(template, values, *, outputs, source):
    """Restore scalar point predictions in template order, without inheriting verification."""
    shape, _ = _layout(template)
    values = _finite(values)
    if not outputs or values.shape != (int(np.prod(shape)), len(outputs)):
        raise ValueError("Expected one row per point and one column per output")
    m = template.manifest
    arrays = dict(template.arrays)
    for old in m.fields.variables:
        arrays.pop(old.data.key, None)
    fields = []
    for i, (name, unit) in enumerate(outputs.items()):
        if not unit or unit == "unknown":
            raise ValueError("Declare output units")
        a = values[:, i].reshape(shape).copy()
        fields.append(Field.from_array(name, a, unit=unit, axes=m.mesh.axis_names))
        arrays[f"field:{name}"] = a
    return PhysicsDataBundle.from_arrays(
        arrays, fields=fields, mesh=m.mesh, geometry=m.geometry, physics=m.physics,
        source=source, license=m.provenance.license, adapter="operator_exchange",
        config={"parent_digest": template.digest()},
    )


def predict_pdeformer(model, dag, template, *, outputs, inference=None, chunk_size=8192):
    """Evaluate the supplied equation on the template grid in model coordinates."""
    mesh = template.manifest.mesh
    if mesh.kind != "grid" or mesh.axis_names != ["t", "x", "y", "z"]:
        raise ValueError("Expected grid axes t,x,y,z including singleton dimensions")
    shape, vectors = _layout(template)
    axes = dict(zip(mesh.axis_names, vectors))
    for v in vectors:
        if not np.array_equal(v, v.astype(np.float32).astype(v.dtype)):
            raise ValueError("Declare grid coordinates at PDEformer float32 precision")
    result = pdeformer_grid(model, dag, **axes, inference=inference, chunk_size=chunk_size)
    return prediction_bundle(template, result.reshape(int(np.prod(shape)), -1),
                             outputs=outputs, source="PDEformer-2")


def predict_transolver(model, bundle, *, coordinates, fields, outputs, chunk_size=None):
    """Run a PyTorch Transolver-3 in eval mode on one point set."""
    import torch

    if model.training:
        raise ValueError("Call model.eval() before inference")
    if "t" in bundle.axes and len(bundle.axis_array("t")) != 1:
        raise ValueError("Select one time slice before mesh inference")
    a = point_features(bundle, coordinates=coordinates, fields=fields)
    param = next(model.parameters())
    with torch.no_grad():
        x = torch.as_tensor(a, device=param.device, dtype=param.dtype)
        if not torch.isfinite(x).all():
            raise ValueError("Input overflow in model dtype")
        y = mesh_forward(model, "transolver3", x, chunk_size=chunk_size)
        return prediction_bundle(bundle, y.cpu().numpy(), outputs=outputs, source="Transolver-3")
