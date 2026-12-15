"""Split conformal intervals using independent geometry groups as calibration units."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldCalibration:
    alpha: float
    radius: float
    groups: int

    def interval(self, prediction):
        p = np.asarray(prediction, dtype=float)
        if not p.size or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        return {
            "lower": p - self.radius,
            "upper": p + self.radius,
            "nominal_coverage": 1 - self.alpha,
            "calibration_groups": self.groups,
            "method": "group_max_absolute_split_conformal",
        }


def calibrate(records, *, training_geometry_ids, alpha=0.1):
    """Records contain geometry_id, prediction and reference in one common physical unit."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    training = set(training_geometry_ids)
    if not training:
        raise ValueError("Declare all model fitting and selection geometry IDs")
    scores = {}
    for row in records:
        group = row["geometry_id"]
        if group in training:
            raise ValueError("Calibration geometry overlaps fitting or selection")
        p, y = np.asarray(row["prediction"], dtype=float), np.asarray(row["reference"], dtype=float)
        if p.shape != y.shape or not p.size or not np.isfinite(p).all() or not np.isfinite(y).all():
            raise ValueError("Invalid calibration fields")
        score = float(np.max(np.abs(p - y)))
        if not math.isfinite(score):
            raise ValueError("Nonfinite calibration score")
        scores[group] = max(scores.get(group, 0.0), score)
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if not n or k > n:
        raise ValueError("Insufficient independent calibration geometries for finite interval")
    return FieldCalibration(alpha, sorted(scores.values())[k - 1], n)
