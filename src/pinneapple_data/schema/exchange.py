"""Inference exchange on PhysicsDataBundle. No implicit interpolation or unit conversion."""
import numpy as np

from .bundle import PhysicsDataBundle
from .models import Field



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
        if not unit.strip() or unit.strip().lower() == "unknown":
            raise ValueError("Declare output units")
        a = values[:, i].reshape(shape).copy()
        fields.append(Field.from_array(name, a, unit=unit, axes=m.mesh.axis_names))
        arrays[f"field:{name}"] = a
    return PhysicsDataBundle.from_arrays(
        arrays, fields=fields, mesh=m.mesh, geometry=m.geometry, physics=m.physics,
        source=source, license=m.provenance.license, adapter="operator_exchange",
        config={"parent_digest": template.digest()},
    )


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return _finite(value)


def point_stage(predict, *, source, coordinates, fields, outputs):
    """Bind a pointwise function, a pipeline.predict_array or a wrapped torch module."""
    def stage(bundle):
        x = point_features(bundle, coordinates=coordinates, fields=fields)
        y = _numpy(predict(x))
        if y.ndim == 1:
            y = y[:, None]
        return prediction_bundle(bundle, y, outputs=outputs, source=source)

    return stage


def grid_stage(predict, *, source, axes, fields, outputs, channel_axis=-1):
    """One unbatched grid. Channels first or last. The callable handles batching."""
    if channel_axis not in (0, -1):
        raise ValueError("Select channels first (0) or last (-1)")

    def stage(bundle):
        _check_grid(bundle, axes)
        shape, _ = _layout(bundle)
        x = point_features(bundle, coordinates={}, fields=fields).reshape(*shape, -1)
        y = _numpy(predict(np.moveaxis(x, -1, channel_axis)))
        if y.ndim != len(shape) + 1:
            raise ValueError("Expected one unbatched grid with a channel axis")
        y = np.moveaxis(y, channel_axis, -1)
        if y.shape != (*shape, len(outputs)):
            raise ValueError("Grid shape or output channel mismatch")
        return prediction_bundle(bundle, y.reshape(-1, len(outputs)), outputs=outputs, source=source)

    return stage


def _check_grid(bundle, axes):
    mesh = bundle.manifest.mesh
    if mesh.kind != "grid" or list(axes.items()) != [(a.name, a.unit) for a in mesh.axes]:
        raise ValueError("Grid axes must match by name, order and unit")
    if any(u == "unknown" for u in axes.values()):
        raise ValueError("Declare grid units")


def solver_stage(solve, *, source, outputs, fields, axes=None, extract=None):
    """Call solve(bundle). Default to SolverOutput.result, or select a field explicitly.

    Declare axes for gridded output. Otherwise require ordered nodal rows on a static mesh.
    """
    def stage(bundle):
        if axes is not None:
            _check_grid(bundle, axes)
        elif bundle.manifest.mesh.kind != "unstructured":
            raise ValueError("Declare axes for structured solver results")
        shape, _ = _layout(bundle)
        if fields:
            point_features(bundle, coordinates={}, fields=fields)
        result = solve(bundle)
        y = _numpy(result.result if extract is None else extract(result))
        if len(outputs) == 1 and y.shape == shape:
            y = y[..., None]
        if not outputs or y.shape != (*shape, len(outputs)):
            raise ValueError("Solver output must match the template layout exactly")
        return prediction_bundle(bundle, y.reshape(-1, len(outputs)), outputs=outputs, source=source)

    return stage


class ExchangeTrace(tuple):
    """Tuple-compatible stage history with corresponding VeriPhysics reports."""

    def __new__(cls, bundles, reports):
        obj = super().__new__(cls, bundles)
        obj.reports = tuple(reports)
        return obj


class ExchangeRejected(ValueError):
    def __init__(self, index, report, blocked):
        self.index = index
        self.report = report
        super().__init__(f"Exchange step {index} blocked by {sorted(blocked)}")


def run_exchange(bundle, *stages, checks=None):
    """Check input (0) and every output (1..N) before allowing downstream use."""
    from pinneapple_veriphysics.check_record import CheckReport, CheckResult
    from pinneapple_veriphysics.findings import FAIL, NOT_RUN, PASS

    from .gates import run_gates

    checks = checks or {}
    if set(checks) - set(range(len(stages) + 1)):
        raise ValueError("Verification step outside the exchange")
    trace, reports = [], []
    for i, stage in enumerate((None, *stages)):
        if i:
            bundle = stage(trace[-1])
        if not isinstance(bundle, PhysicsDataBundle):
            raise TypeError(f"Step {i} did not return a PhysicsDataBundle")
        options = dict(checks.get(i, {}))
        required = {"integrity", "units", "location", *options.pop("require", ())}
        if "reference" in options or "reference_field" in options:
            required.add("reference")
        if "conserved" in options:
            required.add("conservation")
        if "gates" in options:
            raise ValueError("Cannot disable exchange gates")
        gates = run_gates(bundle, **options)
        results = []
        for r in gates.results:
            status = NOT_RUN if r.passed is None else PASS if r.passed else FAIL
            if r.value is not None and not np.isfinite(r.value):
                status = FAIL
            results.append(CheckResult(r.check_id, status, r.value, r.tolerance, r.unit, r.detail))
        report = CheckReport.of(f"Exchange step {i}", results, subject=gates.bundle_digest)
        blocked = required - {r.name for r in results if r.status == PASS}
        if blocked:
            raise ExchangeRejected(i, report, blocked)
        trace.append(bundle)
        reports.append(report)
    return ExchangeTrace(trace, reports)


def torch_predictor(model, *, device=None, dtype=None):
    """Adapt a single-tensor eval module to a point or grid stage, without changing mode."""
    import torch

    def predict(x):
        if model.training:
            raise ValueError("Call model.eval() before inference")
        ref = next(model.parameters(), None)
        with torch.no_grad():
            data = torch.as_tensor(x, device=device or getattr(ref, "device", "cpu"),
                                   dtype=dtype or getattr(ref, "dtype", torch.float32))
            if not torch.isfinite(data).all():
                raise ValueError("Input overflow in model dtype")
            return model(data)

    return predict


def pipeline_stage(pipeline, *, source, coordinates, fields, outputs):
    """Check scalar channel names against a fitted SurrogatePipeline before inference."""
    def stage(bundle):
        state = pipeline.state
        if state is None or state.model_object is None:
            raise RuntimeError("Load a fitted pipeline first")
        model = state.model_object
        if hasattr(model, "input_names"):
            inputs, targets = model.input_names, model.output_names
        else:
            inputs, targets = state.bundle.coords, state.bundle.fields
        if list(inputs) != [*coordinates, *fields] or list(targets) != list(outputs):
            raise ValueError("Pipeline channel names or order do not match")
        if any(bundle.manifest.fields.get(k).components for k in fields):
            raise ValueError("Declare scalar inputs for named pipelines")
        return point_stage(pipeline.predict_array, source=source, coordinates=coordinates,
                           fields=fields, outputs=outputs)(bundle)

    return stage
