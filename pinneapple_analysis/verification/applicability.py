"""Generic applicability evidence; not a physical qualification decision."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Evidence:
    status: str
    score: float | None
    reason: str

class CalibratedDistance:
    """Regularized correlated distance with independent empirical calibration."""
    def fit(self, reference, calibration):
        x, c = np.asarray(reference, float), np.asarray(calibration, float)
        if x.ndim != 2 or c.ndim != 2 or len(x)<2 or len(c)<2 or x.shape[1]!=c.shape[1] or not np.isfinite(x).all() or not np.isfinite(c).all():
            raise ValueError("Independent finite reference and calibration matrices required")
        self.center = x.mean(axis=0)
        cov = np.atleast_2d(np.cov(x, rowvar=False))
        self.precision = np.linalg.inv(cov + np.eye(x.shape[1])*max(float(np.trace(cov))/x.shape[1]*1e-6, 1e-12))
        self.calibration = self.distance(c)
        return self

    def distance(self, x):
        d = np.asarray(x, float)-self.center
        return np.sqrt(np.maximum(0, np.einsum("...i,ij,...j->...", d, self.precision, d)))

    def assess(self, x, alpha=0.05):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0,1)")
        if not hasattr(self, "calibration"):
            return Evidence("unknown", None, "missing reference")
        x = np.asarray(x, float)
        if x.shape != self.center.shape or not np.isfinite(x).all():
            return Evidence("unknown", None, "invalid features")
        p = (1+np.count_nonzero(self.calibration >= self.distance(x)))/(len(self.calibration)+1)
        return Evidence("outside" if p<=alpha else "inside", float(1-p), "empirical tail rank")

def aggregate(evidence):
    evidence = tuple(evidence)
    if any(e.status=="outside" for e in evidence):
        return "outside"
    if not evidence or any(e.status!="inside" for e in evidence):
        return "unknown"
    return "inside"
