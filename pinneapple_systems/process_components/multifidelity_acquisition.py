"""Rank candidate fidelity evaluations by estimated variance reduction per cost."""
import numpy as np


def rank_acquisitions(variance_reduction,cost,eligible,budget):
    v=np.asarray(variance_reduction,float)
    c=np.asarray(cost,float)
    e=np.asarray(eligible,bool)
    if v.ndim!=2 or c.shape!=v.shape or e.shape!=v.shape or not np.isfinite(v).all() or not np.isfinite(c).all() or np.any(v<0) or np.any(c<=0) or not np.isfinite(budget) or budget<=0:
        raise ValueError("Invalid acquisition inputs")
    scores=v/c
    chosen=[]
    remaining=float(budget)
    used=set()
    for flat in np.argsort(-scores.ravel(),kind="stable"):
        i,j=np.unravel_index(flat,v.shape)
        if i in used or not e[i,j] or c[i,j]>remaining or v[i,j]<=0:
            continue
        chosen.append({"candidate":int(i),"fidelity":int(j),"cost":float(c[i,j]),"score":float(scores[i,j])})
        remaining-=c[i,j]
        used.add(i)
    return {"selected":chosen,"remaining_budget":remaining,"note":"Variance reductions are caller estimates; no posterior batch update"}
