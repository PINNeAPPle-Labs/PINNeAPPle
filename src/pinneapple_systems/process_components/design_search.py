"""Reusable finite-design screening; no claim of global optimality."""
import numpy as np


def pareto_front(objectives, feasible):
    a=np.asarray(objectives,float)
    mask=np.asarray(feasible,bool)
    if a.ndim!=2 or mask.shape!=(len(a),) or not np.all(np.isfinite(a[mask])):
        raise ValueError("Invalid objectives")
    ids=np.flatnonzero(mask)
    return [int(i) for i in ids if not any(np.all(a[j]<=a[i]) and np.any(a[j]<a[i]) for j in ids)]


def empirical_summary(values):
    a=np.asarray(values,float)
    if a.ndim!=2 or len(a)<2 or not np.all(np.isfinite(a)):
        raise ValueError("At least two finite observations required")
    return dict(count=len(a),mean=a.mean(0).tolist(),std=a.std(0,ddof=1).tolist(),
                p05=np.quantile(a,.05,axis=0).tolist(),median=np.median(a,axis=0).tolist(),
                p95=np.quantile(a,.95,axis=0).tolist())
