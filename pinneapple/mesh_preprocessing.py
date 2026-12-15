"""Mesh representation utilities with explicit interpolation coverage."""

import numpy as np


def mesh_edges(cells, *, n_points, cell_type):
    """Return bidirectional unique edges for supported linear cell types."""
    patterns = {
        "line": [(0, 1)],
        "triangle": [(0, 1), (1, 2), (2, 0)],
        "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],
        "tetra": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        "hexahedron": [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ],
    }
    if cell_type not in patterns:
        raise ValueError(f"Unsupported cell type: {cell_type}")
    cells = np.asarray(cells)
    pattern = patterns[cell_type]
    width = 1 + max(max(pair) for pair in pattern)
    if cells.ndim != 2 or cells.shape[1] != width or cells.dtype.kind not in "iu":
        raise ValueError("Invalid cell connectivity")
    if n_points < 1 or np.any(cells < 0) or np.any(cells >= n_points):
        raise ValueError("Cell index outside mesh")
    if any(len(set(row)) != width for row in cells):
        raise ValueError("Repeated vertex in cell")
    edges = np.concatenate([cells[:, pair] for pair in pattern], axis=0)
    return np.unique(np.concatenate([edges, edges[:, ::-1]], axis=0), axis=0).T


def interpolate_grid(points, values, axes, *, domain_mask):
    """Linear scattered interpolation; caller supplies physical domain mask.

    Convex-hull interpolation alone cannot identify holes or solid obstacles.
    Invalid locations remain NaN and must be masked before model training.
    """
    from scipy.interpolate import LinearNDInterpolator

    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    axes = tuple(np.asarray(a, dtype=float) for a in axes)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(axes) != points.shape[1]:
        raise ValueError("Expected 2D or 3D coordinates and matching axes")
    if (
        values.ndim != 2
        or len(values) != len(points)
        or not np.isfinite(points).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected aligned finite point fields")
    if any(
        a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0)
        for a in axes
    ):
        raise ValueError("Grid axes must be finite and strictly increasing")
    shape = tuple(map(len, axes))
    mask = np.asarray(domain_mask)
    if mask.shape != shape or mask.dtype.kind != "b" or not mask.any():
        raise ValueError("Provide a nonempty boolean physical domain mask")
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    result = LinearNDInterpolator(points, values)(grid)
    valid = mask & np.isfinite(result).all(axis=-1)
    result[~valid] = np.nan
    return {
        "fields": result,
        "valid_mask": valid,
        "coverage": float(valid.sum() / mask.sum()),
        "axes": axes,
    }
