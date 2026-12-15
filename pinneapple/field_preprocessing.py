"""Array-level preprocessing contracts; no implicit interpolation or meshing."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, training_fields):
        arrays = [np.asarray(x, dtype=float) for x in training_fields]
        if not arrays or any(x.ndim < 2 or x.size == 0 or not np.isfinite(x).all() for x in arrays):
            raise ValueError("Expected finite nonempty training fields with a final channel axis")
        values = np.concatenate([x.reshape(-1, x.shape[-1]) for x in arrays])
        scale = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(scale == 0, 1.0, scale))

    def transform(self, values):
        values = np.asarray(values)
        if values.ndim < 2 or values.shape[-1] != self.mean.size or not np.isfinite(values).all():
            raise ValueError("Invalid field shape or values")
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return np.asarray(values) * self.scale + self.mean


def prepare_fields(architecture, fields, *, coordinates=None, edges=None, physics=None):
    """Validate already discretized fields; return explicit backend inputs.

    Grid fields use spatial axes followed by channels. Graph and PINN
    fields use node/point rows. Physics is required for PINN preparation.
    """
    architecture = architecture.lower()
    fields = np.asarray(fields)
    if not fields.size or not np.isfinite(fields).all():
        raise ValueError("Fields must be nonempty and finite")
    if architecture in ("fno", "unet"):
        if fields.ndim not in (2, 3, 4):
            raise ValueError("Expected 1D/2D/3D grid with final channel axis")
        return {"fields": np.moveaxis(fields, -1, 0), "representation": "grid"}
    if architecture not in ("gnn", "pinn"):
        raise ValueError(f"Unsupported architecture: {architecture}")
    coordinates = np.asarray(coordinates)
    if (
        fields.ndim != 2
        or coordinates.ndim != 2
        or len(fields) != len(coordinates)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected aligned finite point coordinates and fields")
    result = {"fields": fields, "coordinates": coordinates}
    if architecture == "gnn":
        edges = np.asarray(edges)
        if (
            edges.ndim != 2
            or edges.shape[0] != 2
            or not np.issubdtype(edges.dtype, np.integer)
            or np.any(edges < 0)
            or np.any(edges >= len(fields))
        ):
            raise ValueError("Expected valid integer edge indices of shape (2, E)")
        return dict(result, edges=edges, representation="graph")
    if physics is None:
        raise ValueError("PINN requires an explicit physics specification")
    return dict(result, physics=physics, representation="points")
