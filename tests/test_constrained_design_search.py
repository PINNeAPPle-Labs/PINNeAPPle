import numpy as np
import pytest
from pinneapple_design.generative.constrained_search import rank_candidates

def test_excludes_repeats_and_is_deterministic():
    x=np.array([[0.],[.2],[.5],[.85]])
    y=np.array([0.,.45,.8,np.nan]);g=x[:,0]
    c=np.linspace(0,1,101)[:,None]
    args=(x,y,g,c,[[0.,1.]])
    a=rank_candidates(*args,upper_limit=.7);b=rank_candidates(*args,upper_limit=.7)
    np.testing.assert_equal(a.indices,b.indices)
    assert np.all(np.isneginf(a.acquisition[[0,20,50,85]]))
    assert np.all((a.feasibility_probability>=0)&(a.feasibility_probability<=1))
    assert .5<float(c[a.indices[0],0])<.85

def test_missing_objective_still_fits_constraint():
    x=np.array([[0.],[.3],[.8],[1.]])
    a=rank_candidates(x,[0.,2.,np.nan,np.nan],x[:,0],[[.35],[.95]],[[0,1]],upper_limit=.5)
    assert a.feasibility_probability[0]>a.feasibility_probability[1]

def test_reject_invalid_and_no_feasible():
    with pytest.raises(ValueError):rank_candidates([[0.],[1.]],[1,2],[1,2],[[.5]],[[0.,1.]])
    with pytest.raises(ValueError):rank_candidates([[0.],[1.]],[1,2],[0,1],[[2]],[[0.,1.]])
    with pytest.raises(ValueError):rank_candidates([[0.],[1.]],[1,2],[0,np.nan],[[.5]],[[0.,1.]])
