"""Monitor changes in observed prediction errors; labels are required."""
import numpy as np

from .drift_monitor import drift_test


def residual_drift(reference_truth,reference_prediction,recent_truth,recent_prediction,**kwargs):
    a,b,c,d=map(lambda x:np.asarray(x,float),(reference_truth,reference_prediction,recent_truth,recent_prediction))
    if a.shape!=b.shape or c.shape!=d.shape:
        raise ValueError("truth and prediction shapes differ")
    if a.ndim==1:
        a,b=a[:,None],b[:,None]
    if c.ndim==1:
        c,d=c[:,None],d[:,None]
    return drift_test(a-b,c-d,**kwargs)
