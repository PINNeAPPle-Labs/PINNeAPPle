import numpy as np

from pinneapple_systems.process_components.active_sampling import select_candidates
from pinneapple_systems.process_components.gaussian_surrogate import fit_gp


def test_acquisition():
    x=np.linspace(0,1,40)[:,None]
    model=fit_gp(x,np.sin(x))
    lo,hi=model["lower"][0],model["upper"][0]
    pool=np.linspace(lo,hi,201)[:,None]
    result=select_candidates(model,pool,x,batch=5)
    assert len(result)==5
    assert len({p["index"] for p in result})==5
    assert all(p["distance"]>1e-8 for p in result)
    assert result==select_candidates(model,pool,x,batch=5)

def test_duplicates():
    x=np.linspace(0,1,40)[:,None]
    model=fit_gp(x,x)
    pool=x[model["train_indices"]]
    assert select_candidates(model,pool,x)==[]
