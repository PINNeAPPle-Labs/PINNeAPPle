"""Generic greedy batch acquisition inside a fitted GP training box."""
import numpy as np
from scipy.spatial.distance import cdist

from .gaussian_surrogate import predict_gp


def select_candidates(model,candidates,observed,batch=4,exploration=.5):
    x=np.asarray(candidates,float)
    obs=np.asarray(observed,float)
    lo=np.asarray(model["lower"])
    hi=np.asarray(model["upper"])
    if x.ndim!=2 or obs.ndim!=2 or x.shape[1]!=len(lo) or obs.shape[1]!=len(lo) or not 1<=len(x)<=1024 or not 1<=len(obs)<=512 or not np.isfinite(obs).all() or not np.isfinite(x).all():
        raise ValueError("Invalid candidate arrays")
    if not isinstance(batch,int) or not 1<=batch<=32 or not 0<=exploration<=1:
        raise ValueError("Invalid acquisition settings")
    pred=predict_gp(model,x)
    uncertainty=np.mean(np.asarray(pred["std"])/np.asarray(model["scale"]),axis=1)
    uncertainty/=max(float(uncertainty.max()),1e-15)
    z=(x-lo)/(hi-lo)
    zo=(obs-lo)/(hi-lo)
    distance=cdist(z,zo).min(axis=1)
    selected=[]
    for _ in range(min(batch,len(x))):
        score=(1-exploration)*uncertainty+exploration*distance/np.sqrt(x.shape[1])
        score[distance<=1e-8]=-np.inf
        i=int(np.argmax(score))
        if not np.isfinite(score[i]):
            break
        selected.append({"index":i,"inputs":x[i].tolist(),"score":float(score[i]),
                         "normalized_uncertainty":float(uncertainty[i]),"distance":float(distance[i])})
        distance=np.minimum(distance,cdist(z,z[i:i+1])[:,0])
    return selected
