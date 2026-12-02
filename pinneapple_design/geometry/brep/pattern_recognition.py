"""Detect candidate equally spaced linear arrays of feature centers."""
import numpy as np


def linear_pattern(centers, *, tolerance=1e-6):
    x=np.asarray(centers,float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<3 or not np.isfinite(x).all() or tolerance<=0:
        return None
    centered=x-x.mean(0)
    _,_,vt=np.linalg.svd(centered,full_matrices=False)
    axis=vt[0]
    projection=centered@axis
    if np.max(np.linalg.norm(centered-projection[:,None]*axis,axis=1))>tolerance:
        return None
    order=np.argsort(projection)
    gaps=np.diff(projection[order])
    pitch=float(gaps.mean())
    if pitch<=tolerance or np.max(np.abs(gaps-pitch))>tolerance:
        return None
    return {"indices":order.tolist(),"axis":axis.tolist(),"pitch":pitch,"confirmed":False}
