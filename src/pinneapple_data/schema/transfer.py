"""Linear nodal transfer in a shared Cartesian frame, without extrapolation."""
import numpy as np

from .bundle import PhysicsDataBundle
from .exchange import _layout, point_features
from .models import Field


def _frame(bundle):
    shape, vectors = _layout(bundle)
    m = bundle.manifest
    if m.mesh.kind == "grid":
        names = m.mesh.axis_names
        units = [a.unit for a in m.mesh.axes]
        if set(names) - set("xyz") or len(set(units)) != 1:
            raise ValueError("Expected static Cartesian axes in one unit")
    else:
        names = list("xyz"[:len(vectors)])
        units = [m.geometry.units]
    if units[0] == "unknown" or len(names) != len(vectors):
        raise ValueError("Unknown spatial frame")
    return shape, vectors, names, units[0]


def _simplices(bundle, nodes, query, values):
    """Reference implementation for small meshes. Never triangulate across holes."""
    out = np.empty((len(query), values.shape[1]))
    pending = np.ones(len(query), dtype=bool)
    for _, kind, ref, boundary in bundle.manifest.mesh.all_cells():
        if boundary:
            continue
        width = {"triangle": 3, "tetra": 4}.get(kind)
        cells = bundle.array(ref.key)
        if (not width or cells.ndim != 2 or cells.shape[1] != width
                or cells.dtype.kind not in "iu" or np.any(cells < 0) or np.any(cells >= len(nodes))):
            raise ValueError("Expected valid linear triangle or tetra connectivity")
        for ids in cells:
            p = nodes[ids]
            basis = (p[1:] - p[0]).T
            if np.linalg.matrix_rank(basis) != width - 1:
                raise ValueError("Degenerate simplex")
            idx = np.flatnonzero(pending & np.all((query >= p.min(0)) & (query <= p.max(0)), axis=1))
            if not len(idx):
                continue
            delta = query[idx] - p[0]
            w = np.linalg.lstsq(basis, delta.T, rcond=None)[0].T
            on_plane = np.linalg.norm(w @ basis.T - delta, axis=1) <= 1e-12 * np.linalg.norm(basis)
            weights = np.column_stack((1 - w.sum(1), w))
            inside = on_plane & (weights.min(1) >= -1e-12)
            out[idx[inside]] = weights[inside] @ values[ids]
            pending[idx[inside]] = False
    if pending.any():
        raise ValueError("Target outside source cells or unsupported topology")
    return out


def transfer(source, target, *, fields):
    """Interpolate selected nodal fields onto target geometry in the same physical frame."""
    _, axes, names, unit = _frame(source)
    shape, target_axes, dest, other = _frame(target)
    # CAE readers store planar XY nodes as XYZ. Drop only exact zero padding.
    if (len(names) == 3 and set(dest) == {"x", "y"} and
            source.manifest.mesh.kind == "unstructured" and np.all(axes[2] == 0)):
        axes, names = axes[:2], names[:2]
    if (len(dest) == 3 and set(names) == {"x", "y"} and
            target.manifest.mesh.kind == "unstructured" and np.all(target_axes[2] == 0)):
        dest = dest[:2]
    if unit != other or set(names) != set(dest):
        raise ValueError("Coordinate names and units must agree")
    if not fields:
        raise ValueError("Select fields for transfer")
    query = point_features(target, coordinates=dict.fromkeys(names, unit), fields={}).astype(float)
    data = point_features(source, coordinates={}, fields=fields).astype(float)
    if source.manifest.mesh.kind == "grid":
        from scipy.interpolate import RegularGridInterpolator

        grid = data.reshape(*(len(a) for a in axes), -1)
        result = RegularGridInterpolator(axes, grid, bounds_error=True)(query)
    else:
        result = _simplices(source, np.column_stack(axes).astype(float), query, data)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite interpolation")
    m = target.manifest
    old = {f.data.key for f in m.fields.variables}
    arrays = {k: v for k, v in target.arrays.items() if k not in old}
    specs = []
    offset = 0
    for name in fields:
        f = source.manifest.fields.get(name)
        n = len(f.components) or 1
        a = result[:, offset:offset+n].reshape(shape + ((n,) if f.components else ())).copy()
        offset += n
        arrays["field:" + name] = a
        specs.append(Field.from_array(name, a, unit=f.unit, components=f.components, axes=m.mesh.axis_names))
    return PhysicsDataBundle.from_arrays(
        arrays, fields=specs, mesh=m.mesh, geometry=m.geometry, physics=source.manifest.physics,
        source="linear nodal transfer", adapter="transfer",
        license=(m.provenance.license if m.provenance.license == source.manifest.provenance.license
                 else "unknown"),
        config={"parent_digest": source.digest(), "target_digest": target.digest()},
    )


def on_mesh(target, *, fields):
    """Bind a destination once. Dispatch the interpolation method from the source topology."""
    return lambda bundle: transfer(bundle, target, fields=fields)
