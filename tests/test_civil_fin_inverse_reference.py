"""Independent civil thermal controls and inference checks."""
import numpy as np

from pinneapple_analysis.inverse_problems.civil_fin_inverse_reference import (
    GROUPS,
    analytic,
    generate,
    native,
    posterior,
    study,
    train_prior,
)
from pinneapple_analysis.inverse_problems.models import PinFinModel


def test_legacy_convective_tip_formula():
    x=np.linspace(0,1,6)
    t,q=analytic(25,16,.005,.05,80,25,x)
    model=PinFinModel()
    params={"h":25,"k":16,"T_base":80,"T_air":25}
    np.testing.assert_allclose(t,model.predict(params,{"x_mm":x*50}))
    np.testing.assert_allclose(q,model.predict(params,{"x_mm":[0.]},observable=np.array(["q_base"])))


def test_native_mesh_and_balance():
    result=study()
    coarse,fine=result["mesh"][0],result["mesh"][-1]
    assert fine["temp_rmse"]<coarse["temp_rmse"]/100
    assert fine["flux_relative"]<coarse["flux_relative"]/100
    assert fine["energy_residual"]<1e-9
    assert result["scaled_temperature_max_delta"]<1e-10
    np.testing.assert_allclose(result["scaled_flux_ratio"],2)
    s,t,q,b=native(25,16,.005,.05,80,25)
    assert s[0]==0 and s[-1]==1
    assert np.all((t>=25)&(t<=80))
    assert q>0 and b<1e-9


def test_synthetic_posterior_flux_observation():
    data=generate()
    mean,cov=train_prior(data["theta"][GROUPS["train"]])
    temp=posterior(data["calibration"][0],data["flux_observed"][0],data["geometry"][0],mean,cov,"hk_temp")
    flux=posterior(data["calibration"][0],data["flux_observed"][0],data["geometry"][0],mean,cov,"hk_flux")
    assert np.linalg.det(flux["cov"])<np.linalg.det(temp["cov"])
    assert np.all(flux["sd"]>0)
    assert not set(GROUPS["train"]) & set(GROUPS["locked"])
