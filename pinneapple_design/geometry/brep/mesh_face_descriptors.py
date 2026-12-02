"""Derive approximate face descriptors and adjacency from a shared tessellation."""
import numpy as np

from .semantic_mapping import Face


def describe_mesh(body, mesh, *, length_scale):
    if not np.isfinite(length_scale) or length_scale<=0:
        raise ValueError("positive common length scale required")
    v=np.asarray(mesh.vertices,float)
    t=np.asarray(mesh.triangles,int)
    ids=np.asarray(mesh.face_id,int)
    kinds={f.index:f.kind for f in body.faces}
    if set(ids)!=set(kinds):
        raise ValueError("incomplete face tessellation")
    edges={}
    neighbors={i:set() for i in kinds}
    for tri,i in zip(t,ids,strict=True):
        for a,b in zip(tri,np.roll(tri,-1),strict=True):
            edges.setdefault(tuple(sorted((a,b))),set()).add(i)
    for group in edges.values():
        for i in group:
            neighbors[i].update(group-{i})
    result=[]
    for i,kind in kinds.items():
        pts=v[t[ids==i]]
        areas=np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)/2
        if not np.isfinite(areas).all() or areas.sum()<=0:
            raise ValueError("degenerate face")
        center=np.average(pts.mean(1),axis=0,weights=areas)/length_scale
        result.append(Face(str(i),kind,tuple(center),float(areas.sum()/length_scale**2),tuple(str(j) for j in sorted(neighbors[i]))))
    return result
