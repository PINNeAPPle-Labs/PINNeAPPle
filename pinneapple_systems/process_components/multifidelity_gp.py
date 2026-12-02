"""Residual learning with a deterministic low-fidelity evaluator.
High-fidelity observations must be paired at identical operating points.
"""
import numpy as np

from .gaussian_surrogate import fit_gp, predict_gp


def fit_residual_gp(x,low,high,seed=42):
    x,low,high=(np.asarray(v,float) for v in (x,low,high))
    if low.ndim!=2 or low.shape!=high.shape or x.ndim!=2 or len(x)!=len(low) or not all(np.isfinite(v).all() for v in (x,low,high)):
        raise ValueError("Invalid paired observations")
    gp=fit_gp(x,high-low,seed=seed)
    ids=np.asarray(gp["heldout_indices"])
    inside=np.all((x[ids]>=gp["lower"])&(x[ids]<=gp["upper"]),axis=1)
    ids=ids[inside]
    metrics=None
    if len(ids):
        correction=np.asarray(predict_gp(gp,x[ids])["mean"])
        metrics={"baseline_rmse":np.sqrt(np.mean((low[ids]-high[ids])**2,axis=0)).tolist(),
                 "corrected_rmse":np.sqrt(np.mean((low[ids]+correction-high[ids])**2,axis=0)).tolist(),
                 "evaluated_count":len(ids)}
    return {"residual_model":gp,"metrics":metrics,"qualification":"not_qualified"}

def predict_residual_gp(model,x,low):
    pred=predict_gp(model["residual_model"],x)
    low=np.asarray(low,float)
    correction=np.asarray(pred["mean"])
    if low.shape!=correction.shape or not np.isfinite(low).all():
        raise ValueError("Invalid paired baseline predictions")
    return {"mean":(low+correction).tolist(),"correction":pred["mean"],"std":pred["std"],
            "uncertainty":"Uncalibrated residual posterior conditional on deterministic baseline",
            "qualification":"not_qualified"}
