"""Analytic feature hypotheses; surface type alone never establishes feature semantics."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureHypothesis:
    face_id: str
    candidates: tuple[str,...]
    confirmed: bool = False

def recognize(descriptors):
    kinds={"cylinder":("hole","boss","cylindrical_channel"),"torus":("fillet","toroidal_surface"),"cone":("chamfer","conical_surface"),"plane":("extrusion_face","planar_face"),"sphere":("spherical_surface",)}
    return tuple(FeatureHypothesis(d["id"],kinds.get(d["kind"].lower(),("unknown",))) for d in descriptors)
