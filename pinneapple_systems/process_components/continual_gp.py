"""Compare successive GP fits on the same reserved evaluation set."""
import numpy as np

from .gaussian_surrogate import fit_gp, predict_gp


def update_gp(previous_x,previous_y,new_x,new_y,holdout_x,holdout_y,seed=42):
    px,py,nx,ny,hx,hy=[np.asarray(v,float) for v in (previous_x,previous_y,new_x,new_y,holdout_x,holdout_y)]
    if any(v.ndim!=2 or not len(v) or not np.isfinite(v).all() for v in (px,py,nx,ny,hx,hy)):
        raise ValueError("Invalid datasets")
    if px.shape[1]!=nx.shape[1] or px.shape[1]!=hx.shape[1] or py.shape[1]!=ny.shape[1] or py.shape[1]!=hy.shape[1] or len(px)!=len(py) or len(nx)!=len(ny) or len(hx)!=len(hy):
        raise ValueError("Dataset schema mismatch")
    x=np.vstack((px,nx))
    y=np.vstack((py,ny))
    if len(np.unique(x,axis=0))!=len(x) or set(map(tuple,x)) & set(map(tuple,hx)):
        raise ValueError("Duplicate training points or holdout leakage")
    old=fit_gp(px,py,seed=seed)
    new=fit_gp(x,y,seed=seed)
    inside=np.all((hx>=np.maximum(old["lower"],new["lower"]))&(hx<=np.minimum(old["upper"],new["upper"])),axis=1)
    metrics=None
    if inside.any():
        def rmse(model):
            return np.sqrt(np.mean((np.asarray(predict_gp(model,hx[inside])["mean"])-hy[inside])**2,axis=0))
        a,b=rmse(old),rmse(new)
        metrics={"previous_rmse":a.tolist(),"candidate_rmse":b.tolist(),"non_regression":bool(np.all(b<=a))}
    return {"candidate":new,"metrics":metrics,"evaluation_count":int(inside.sum()),
            "holdout_count":len(hx),"promotion_authorized":False,"qualification":"not_qualified"}
