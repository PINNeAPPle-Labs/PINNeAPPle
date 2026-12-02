import numpy as np
import pytest

from pinneapple_systems.process_components.multifidelity_gp import (
    fit_residual_gp,
    predict_residual_gp,
)


def test_residual():
    x=np.linspace(0,1,60)[:,None]
    low=2*x
    high=low+.5+.1*np.sin(x)
    model=fit_residual_gp(x,low,high)
    assert model["metrics"]["corrected_rmse"][0]<model["metrics"]["baseline_rmse"][0]
    out=predict_residual_gp(model,[[.5]],[[1.]])
    assert out["mean"][0][0]==pytest.approx(1.5+.1*np.sin(.5),abs=.005)
    assert out["qualification"]=="not_qualified"
    with pytest.raises(ValueError):
        predict_residual_gp(model,[[2.]],[[4.]])
