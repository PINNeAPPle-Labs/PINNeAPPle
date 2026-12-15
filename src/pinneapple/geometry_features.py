"""Deterministic geometric features; no inferred physical boundary conditions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraphFeatures:
    origin: tuple
    length_scale: float
    include_degree: bool = True
    include_edge_length: bool = True

    def __call__(self, points, edges):
        points = np.asarray(points, dtype=float)
        edges = np.asarray(edges)
        origin = np.asarray(self.origin, dtype=float)
        if points.ndim != 2 or not len(points) or origin.shape != (points.shape[1],):
            raise ValueError("Invalid points or origin")
        if (
            not np.isfinite(points).all()
            or not np.isfinite(origin).all()
            or not np.isfinite(self.length_scale)
            or self.length_scale <= 0
        ):
            raise ValueError("Invalid geometry scaling")
        if (
            edges.ndim != 2
            or edges.shape[0] != 2
            or edges.dtype.kind not in "iu"
            or np.any(edges < 0)
            or np.any(edges >= len(points))
        ):
            raise ValueError("Invalid edges")
        normalized = (points - origin) / self.length_scale
        features = [normalized]
        src, dst = edges
        degree = np.bincount(src, minlength=len(points))
        if self.include_degree:
            features.append(degree[:, None])
        if self.include_edge_length:
            lengths = np.linalg.norm(normalized[src] - normalized[dst], axis=1)
            sums = np.bincount(src, weights=lengths, minlength=len(points))
            features.append((sums / np.maximum(degree, 1))[:, None])
        return np.concatenate(features, axis=1).astype(np.float32)
