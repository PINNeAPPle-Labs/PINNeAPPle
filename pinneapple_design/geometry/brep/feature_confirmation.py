"""Conservative classification using signed curvature and adjacency evidence."""
import math


def classify_cylinder(kind, curvature, radius, *, tolerance=.05):
    if kind!="cylinder" or curvature is None or radius is None:
        return "unknown"
    if not all(map(math.isfinite,(curvature,radius,tolerance))) or radius<=0 or not 0<tolerance<1:
        return "unknown"
    if abs(abs(curvature)*radius-1)>tolerance:
        return "unknown"
    return "concave_cylindrical_wall" if curvature<0 else "convex_cylindrical_wall"

def segment_faces(faces, compatible):
    """Connected components of compatible adjacent faces; no inferred adjacency."""
    from .semantic_mapping import adjacency
    graph=adjacency(faces)
    by_id={f.id:f for f in faces}
    seen=set()
    groups=[]
    for root in graph:
        if root in seen:
            continue
        stack=[root]
        seen.add(root)
        group=[]
        while stack:
            i=stack.pop()
            group.append(i)
            for j in graph[i]:
                if j not in seen and compatible(by_id[i],by_id[j]) and compatible(by_id[j],by_id[i]):
                    seen.add(j)
                    stack.append(j)
        groups.append(tuple(sorted(group)))
    return tuple(groups)
