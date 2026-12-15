"""Coarse geometry applicability screening, not a physics approval."""

import numpy as np


def descriptor(points, edges):
    p = np.asarray(points, dtype=float)
    e = np.asarray(edges)
    if p.ndim != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid coordinates")
    if (
        e.ndim != 2
        or e.shape[0] != 2
        or e.dtype.kind not in "iu"
        or not e.shape[1]
        or np.any(e < 0)
        or np.any(e >= len(p))
    ):
        raise ValueError("Invalid connectivity")
    lengths = np.linalg.norm(p[e[0]] - p[e[1]], axis=1)
    return np.r_[np.ptp(p, axis=0), np.mean(lengths), np.std(lengths), len(p), e.shape[1] / len(p)]


def fit_envelope(records):
    values = np.stack([descriptor(r["coordinates"], r["edges"]) for r in records])
    return {
        "minimum": values.min(axis=0).tolist(),
        "maximum": values.max(axis=0).tolist(),
        "training_cases": len(values),
    }


def screen_geometry(points, edges, envelope, *, tolerance=0.05):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    v = descriptor(points, edges)
    lo, hi = np.asarray(envelope["minimum"]), np.asarray(envelope["maximum"])
    if (
        lo.shape != v.shape
        or hi.shape != v.shape
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or np.any(lo > hi)
    ):
        raise ValueError("Invalid envelope")
    margin = tolerance * np.maximum(np.maximum(abs(lo), abs(hi)), 1e-12)
    outside = np.flatnonzero((v < lo - margin) | (v > hi + margin))
    return {
        "status": "OUTSIDE_ENVELOPE" if len(outside) else "INSIDE_ENVELOPE",
        "outside_descriptor_indices": outside.tolist(),
        "descriptor": v.tolist(),
        "physics_verified": False,
    }
