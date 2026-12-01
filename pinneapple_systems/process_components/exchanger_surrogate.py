"""Polynomial ridge baseline with held-out metrics and strict box guard."""
import numpy as np
from itertools import combinations_with_replacement


def _features(x):
    return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i,j in combinations_with_replacement(range(x.shape[1]),2)])


def fit_surrogate(x,y,seed=42,ridge=1e-6):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not 1<=x.shape[1]<=8 or not 1<=y.shape[1]<=8 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.isfinite(ridge) or ridge<=0:
        raise ValueError("Invalid training data")
    d=x.shape[1]
    p=1+d+d*(d+1)//2
    ntest=max(3,int(.2*len(x)))
    if len(x)-ntest<2*p:
        raise ValueError("Insufficient training samples")
    ids=np.random.default_rng(seed).permutation(len(x))
    tr,te=ids[ntest:],ids[:ntest]
    lo,hi=x[tr].min(0),x[tr].max(0)
    if np.any(hi<=lo):
        raise ValueError("Constant feature")
    z=2*(x-lo)/(hi-lo)-1
    a=_features(z[tr])
    coef=np.linalg.solve(a.T@a+ridge*np.eye(p),a.T@y[tr])
    err=_features(z[te])@coef-y[te]
    inside=np.all((x[te]>=lo)&(x[te]<=hi),axis=1)
    return {"lower":lo.tolist(),"upper":hi.tolist(),"coefficients":coef.tolist(),
            "heldout_mae":np.mean(abs(err),axis=0).tolist(),
            "heldout_rmse":np.sqrt(np.mean(err**2,axis=0)).tolist(),
            "heldout_inside_count":int(inside.sum()),"heldout_count":ntest,
            "train_indices":tr.tolist(),"test_indices":te.tolist(),"qualification":"not_qualified"}


def predict(model,x):
    x=np.asarray(x,float)
    lo,hi=np.asarray(model["lower"]),np.asarray(model["upper"])
    if x.ndim!=2 or x.shape[1]!=len(lo) or not np.all(np.isfinite(x)) or np.any(x<lo) or np.any(x>hi):
        raise ValueError("Outside training bounding box or invalid inputs")
    return (_features(2*(x-lo)/(hi-lo)-1)@np.asarray(model["coefficients"])).tolist()
