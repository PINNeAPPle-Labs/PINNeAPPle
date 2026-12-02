import numpy as np
import pytest

from pinneapple_systems.process_components.gaussian_surrogate import fit_gp, predict_gp


def test_gp():
    x=np.linspace(0,1,60)[:,None]
    y=np.column_stack((np.sin(x[:,0]),2*x[:,0]))
    model=fit_gp(x,y)
    train=np.asarray(model["train_indices"])
    out=predict_gp(model,x[train])
    np.testing.assert_allclose(out["mean"],y[train],atol=.003)
    assert np.all(np.asarray(out["std"])>=0)
    assert model["heldout_count"]==12
    assert not set(model["train_indices"]) & set(model["heldout_indices"])
    with pytest.raises(ValueError):
        predict_gp(model,[[2.]])

def test_invalid_data():
    with pytest.raises(ValueError):
        fit_gp(np.ones((20,1)),np.ones((20,1)))


def test_declared_box_survives_the_split():
    # A campaign samples a declared box; a random training split covers less of it than
    # the campaign did. The declared box is what the model may answer in, and a point
    # outside that box is still refused.
    x=np.linspace(.2,.8,60)[:,None]
    y=np.sin(x)
    extent=fit_gp(x,y,seed=3)
    assert extent["domain"]=="training_extent"
    declared=fit_gp(x,y,seed=3,bounds=([0.],[1.]))
    assert declared["domain"]=="declared"
    assert (declared["lower"],declared["upper"])==([0.],[1.])
    assert predict_gp(declared,[[.05]])
    with pytest.raises(ValueError):
        predict_gp(declared,[[1.05]])
    with pytest.raises(ValueError):
        fit_gp(x,y,bounds=([1.],[0.]))
    with pytest.raises(ValueError):
        fit_gp(x,y,bounds=([0.,0.],[1.]))
