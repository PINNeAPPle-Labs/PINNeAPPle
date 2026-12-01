"""Conservative semantic face mapping for normalized CAD descriptors."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Face:
    id: str
    kind: str
    center: tuple
    area: float
    neighbors: tuple = ()

def adjacency(faces):
    faces = tuple(faces)
    graph = {f.id:set(f.neighbors) for f in faces}
    if len(graph)!=len(faces):
        raise ValueError("duplicate face IDs")
    for key, neighbors in graph.items():
        if key in neighbors or not neighbors <= graph.keys():
            raise ValueError("invalid adjacency")
        if any(key not in graph[n] for n in neighbors):
            raise ValueError("asymmetric adjacency")
    return graph

def map_faces(source, target, *, tolerance, ambiguity=1e-8):
    """Centers and areas must use common normalized units; refuse ambiguous matches."""
    if tolerance<=0 or ambiguity<0:
        raise ValueError("invalid tolerance")
    source, target = tuple(source), tuple(target)
    adjacency(source)
    adjacency(target)
    mapping, rejected = {}, {}
    for a in source:
        candidates = sorted((float(np.linalg.norm(np.asarray(a.center)-b.center))+abs(a.area-b.area), b.id)
                            for b in target if a.kind==b.kind and len(a.neighbors)==len(b.neighbors))
        if not candidates or not np.isfinite(candidates[0][0]) or candidates[0][0]>tolerance:
            rejected[a.id]="missing"
        elif len(candidates)>1 and candidates[1][0]-candidates[0][0]<=ambiguity:
            rejected[a.id]="ambiguous"
        else:
            mapping[a.id]=candidates[0][1]
    for key, value in tuple(mapping.items()):
        if list(mapping.values()).count(value)>1:
            for k in [k for k,v in mapping.items() if v==value]:
                rejected[k]="collision"
                del mapping[k]
    return mapping, rejected

def transfer_tags(tags, mapping):
    missing = set(tags)-mapping.keys()
    if missing:
        raise ValueError("Unmapped tagged faces: "+", ".join(sorted(missing)))
    return {mapping[k]:v for k,v in tags.items()}
