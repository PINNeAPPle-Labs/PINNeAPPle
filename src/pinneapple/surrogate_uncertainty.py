"""Ensemble spread, not calibrated predictive intervals."""

import numpy as np


def ensemble_predict(models, inputs, **kwargs):
    models = tuple(models)
    if len(models) < 2:
        raise ValueError("At least two ensemble members required")
    if len({id(m) for m in models}) != len(models):
        raise ValueError("Duplicate ensemble member")
    if len({m.architecture for m in models}) != 1:
        raise ValueError("Expected a common architecture and feature contract")
    first = models[0].metadata
    for model in models[1:]:
        for key in ("config", "graph_features"):
            if model.metadata.get(key) != first.get(key):
                raise ValueError("Incompatible ensemble feature contracts")
    hashes = [m.metadata.get("weights_sha256") for m in models]
    if any(h is None for h in hashes) or len(set(hashes)) != len(hashes):
        raise ValueError("Distinct persisted weight sets required")
    predictions = np.stack([m.predict(inputs, **kwargs) for m in models])
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite ensemble predictions")
    return {
        "mean": predictions.mean(axis=0),
        "std": predictions.std(axis=0, ddof=1),
        "members": len(models),
        "method": "ensemble_disagreement",
        "calibrated": False,
        "physics_verified": False,
    }
