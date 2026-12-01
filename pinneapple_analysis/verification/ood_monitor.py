"""Independent applicability checks for named physical features."""
from dataclasses import dataclass
import numpy as np
from .applicability import Evidence, CalibratedDistance, aggregate

@dataclass
class FeatureMonitor:
    detectors: dict

    def assess(self, features, alpha=0.05):
        evidence = {}
        for name, detector in self.detectors.items():
            evidence[name] = detector.assess(features[name], alpha) if name in features else Evidence("unknown", None, "missing feature group")
        return aggregate(evidence.values()), evidence

def window_drift(reference, recent):
    """Standardized mean shift, descriptive rather than calibrated."""
    a,b = np.asarray(reference,float),np.asarray(recent,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(a)<2 or len(b)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("finite comparable windows required")
    return np.abs(b.mean(0)-a.mean(0))/np.maximum(a.std(0,ddof=1),1e-12)

def select_candidates(scores, budget):
    """Rank finite candidate acquisition scores; caller defines acquisition."""
    x=np.asarray(scores,float)
    if x.ndim!=1 or budget<0 or not np.isfinite(x).all():
        raise ValueError("invalid acquisition scores or budget")
    return np.argsort(-x,kind="stable")[:budget]
