"""Candidate parameters from analytic surface descriptors, not feature-tree reconstruction."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterCandidate:
    name: str
    face_id: str
    value: float
    unit: str
    kind: str

def discover_candidates(descriptors):
    result=[]
    for face in descriptors:
        kind=face["kind"].lower()
        if kind in ("cylinder","sphere","torus"):
            for key in (("radius","minor_radius","major_radius") if kind=="torus" else ("radius",)):
                if key in face:
                    value=float(face[key])
                    if math.isfinite(value) and value>0:
                        result.append(ParameterCandidate(face["id"]+":"+key,face["id"],value,"model_length",kind))
    return result

def rank_by_sensitivity(candidates, sensitivities):
    """Rank only measured sensitivities; missing values remain unranked."""
    ranked=[(c,float(sensitivities[c.name])) for c in candidates if c.name in sensitivities]
    if any(not math.isfinite(v) for _,v in ranked):
        raise ValueError("nonfinite sensitivity")
    return sorted(ranked,key=lambda item:-abs(item[1]))
