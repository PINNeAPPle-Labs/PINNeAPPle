"""Civil thermal reference, geometry groups and local inference controls."""
import numpy as np

from pinneapple_analysis.inverse_problems.civil_fin_inverse_reference import analytic as fin
from pinneapple_analysis.inverse_problems.civil_rod_inverse_reference import (
    GROUPS,
    MODES,
    analytic,
    fit,
    generate,
    native,
    physical,
    study,
)


def test_uniform_matches_independent_fin():
    x=np.linspace(0,1,13)
    t,q=analytic([30],200,.006,.12,80,22,x)
    t0,q0=fin(30,200,.006,.12,80,22,x)
    np.testing.assert_allclose(t,t0,atol=1e-10)
    np.testing.assert_allclose(q,q0,atol=1e-10)


def test_piecewise_grid_energy():
    for rows in study().values():
        assert rows[-1]["temperature_rmse"]<rows[0]["temperature_rmse"]/100
        assert rows[-1]["flux_relative"]<rows[0]["flux_relative"]/100
        assert rows[-1]["energy"]<1e-9
    x,t,q,b=native([55,35,18,30],200,.006,.12,80,22)
    assert np.all((t>=22)&(t<=80))
    assert x[0]==0 and x[-1]==1 and q>0 and b<1e-9


def test_grouped_fit_and_unknown_base_excluded():
    d=generate()
    for mode in MODES:
        prior=d[mode+"_coeff"][GROUPS["train"]]
        g=d["geometry"][16].copy()
        if mode=="base_bc":
            g[3]=np.nan
            assert np.isfinite(physical(mode,prior.mean(0),g)[4])
        coeff,cov,pred,sd,sv=fit(mode,d[mode+"_cal"][16],g,prior.mean(0),np.cov(prior,rowvar=False)+.03*np.eye(prior.shape[1]))
        assert np.isfinite(coeff).all() and np.linalg.eigvalsh(cov).min()>0
        assert len(pred)==4 and np.all(sd>0) and sv[-1]>0
    assert not set(GROUPS["train"]) & set(GROUPS["locked"])
