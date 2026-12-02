"""Detect candidate complete, equally spaced circular arrays."""
import numpy as np


def circular_pattern(centers, *, tolerance=1e-6):
    x=np.asarray(centers,float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<3 or not np.isfinite(x).all() or not np.isfinite(tolerance) or tolerance<=0:
        return None
    center=x.mean(0)
    q=x-center
    _,s,vt=np.linalg.svd(q,full_matrices=False)
    if s[1]<=tolerance or np.max(np.abs(q@vt[2]))>tolerance:
        return None
    uv=q@vt[:2].T
    radii=np.linalg.norm(uv,axis=1)
    radius=float(radii.mean())
    if radius<=tolerance or np.max(np.abs(radii-radius))>tolerance:
        return None
    angles=np.sort(np.arctan2(uv[:,1],uv[:,0]))
    gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
    if np.max(np.abs(gaps-2*np.pi/len(x)))*radius>tolerance:
        return None
    return {"center":center.tolist(),"normal":vt[2].tolist(),"radius":radius,"count":len(x),"confirmed":False}
