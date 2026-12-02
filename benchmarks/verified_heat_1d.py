"""Analytic steady conduction surrogate benchmark with independent residual checks."""
import numpy as np

from pinneapple_analysis.verification.applicability import CalibratedDistance
from pinneapple_analysis.verification.ood_metrics import ranking_metrics


def run(seed=42):
    rng=np.random.default_rng(seed)
    # T(x)=T0+q*x/k for constant conductivity and prescribed gradient flux.
    def sample(n):
        return rng.uniform([1,1],[3,5],size=(n,2))
    train=sample(200)
    cal=sample(200)
    test=sample(100)
    detector=CalibratedDistance().fit(train,cal)
    x=np.linspace(0,1,101)
    def fields(p):
        return 300+p[:,1,None]/p[:,0,None]*x
    # Fit a linear surrogate in the physics-transformed coordinate q/k.
    def design(p):
        return np.c_[np.ones(len(p)),p[:,1]/p[:,0]]
    weights=np.linalg.lstsq(design(train),fields(train),rcond=None)[0]
    pred=design(test)@weights
    ood=sample(100)+[10,10]
    scores=[detector.assess(p).score for p in np.vstack([test,ood])]
    return {"rmse":float(np.sqrt(np.mean((pred-fields(test))**2))),
            "max_discrete_residual":float(np.max(np.abs(np.diff(pred,n=2,axis=1)/(.01**2)))),
            **ranking_metrics([0]*100+[1]*100,scores)}

if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
