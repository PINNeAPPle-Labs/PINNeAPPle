"""Distribution drift via permutation test on standardized mean shift."""
import numpy as np

from .applicability import Evidence


def drift_test(reference,recent,*,permutations=999,alpha=.05,seed=0):
    a,b=np.asarray(reference,float),np.asarray(recent,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or min(len(a),len(b))<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return Evidence("unknown",None,"invalid windows")
    if permutations<1 or not 0<alpha<1:
        raise ValueError("invalid test settings")
    x=np.concatenate([a,b])
    n=len(a)
    scale=np.maximum(x.std(0),1e-12)
    def statistic(i):
        return float(np.linalg.norm((x[i[:n]].mean(0)-x[i[n:]].mean(0))/scale))
    observed=statistic(np.arange(len(x)))
    rng=np.random.default_rng(seed)
    p=(1+sum(statistic(rng.permutation(len(x)))>=observed for _ in range(permutations)))/(permutations+1)
    return Evidence("outside" if p<=alpha else "inside",1-p,"mean shift permutation test; exchangeability required")
