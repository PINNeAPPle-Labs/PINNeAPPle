"""Small-data independent-output GP with fixed RBF hyperparameters.
Posterior uncertainty is model-based, not calibrated coverage.

The prediction box is the training data's extent unless the caller declares
the design space it sampled (``bounds``), which a campaign sampling a stated
box should always do (see ``exchanger_surrogate``).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .exchanger_surrogate import _box


def _kernel(a,b,length):
    return np.exp(-.5*np.sum(((a[:,None,:]-b[None,:,:])/length)**2,axis=2))

def fit_gp(x,y,seed=42,length=.35,noise=1e-6,bounds=None):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not 12<=len(x)<=512 or not 1<=x.shape[1]<=16 or not 1<=y.shape[1]<=16 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid training arrays")
    if not np.isfinite(length) or not .01<=length<=10 or not np.isfinite(noise) or not 1e-10<=noise<=1:
        raise ValueError("Invalid kernel settings")
    ids=np.random.default_rng(seed).permutation(len(x))
    test,train=ids[:max(3,len(x)//5)],ids[max(3,len(x)//5):]
    lo,hi,domain=_box(bounds,x.shape[1],(x[train].min(0),x[train].max(0)))
    if np.any(hi<=lo):
        raise ValueError("Constant training feature")
    z=(x[train]-lo)/(hi-lo)
    mean,scale=y[train].mean(0),y[train].std(0)
    scale=np.where(scale>0,scale,1.)
    L=cho_factor(_kernel(z,z,length)+noise*np.eye(len(z)),lower=True)
    weights=cho_solve(L,(y[train]-mean)/scale)
    model=dict(lower=lo.tolist(),upper=hi.tolist(),train_x=z.tolist(),weights=weights.tolist(),
               mean=mean.tolist(),scale=scale.tolist(),length=length,noise=noise,
               train_indices=train.tolist(),heldout_indices=test.tolist(),domain=domain,
               qualification="not_qualified")
    inside=np.all((x[test]>=lo)&(x[test]<=hi),axis=1)
    if inside.any():
        pred=predict_gp(model,x[test][inside])
        err=y[test][inside]-np.asarray(pred["mean"])
        sd=np.asarray(pred["std"])
        model["heldout_rmse"]=np.sqrt(np.mean(err**2,axis=0)).tolist()
        model["heldout_95_coverage"]=np.mean(np.abs(err)<=1.96*sd,axis=0).tolist()
    model["heldout_count"]=len(test)
    model["heldout_inside_count"]=int(inside.sum())
    return model

def predict_gp(model,x):
    x=np.asarray(x,float)
    lo,hi=np.asarray(model["lower"]),np.asarray(model["upper"])
    if x.ndim!=2 or x.shape[1]!=len(lo) or not 1<=len(x)<=1024 or not np.isfinite(x).all() or np.any(x<lo) or np.any(x>hi):
        raise ValueError("Prediction outside training box or invalid input")
    z=np.asarray(model["train_x"])
    length=model["length"]
    k=_kernel((x-lo)/(hi-lo),z,length)
    L=cho_factor(_kernel(z,z,length)+model["noise"]*np.eye(len(z)),lower=True)
    var=np.maximum(0,1-np.sum(k*cho_solve(L,k.T).T,axis=1))
    scale=np.asarray(model["scale"])
    mean=(k@np.asarray(model["weights"]))*scale+np.asarray(model["mean"])
    return {"mean":mean.tolist(),"std":(np.sqrt(var)[:,None]*scale).tolist(),
            "qualification":"not_qualified","uncertainty":"uncalibrated latent GP posterior"}
