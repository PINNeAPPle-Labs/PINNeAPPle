"""Independent dimensionless transition and conditional mean controls."""
import numpy as np

from pinneapple_systems.time_series.forecast_lab.stochastic_oscillator_reference import (
    DT,
    HORIZONS,
    conditional_mean,
    generate,
    phi,
    study,
    transition,
    windows,
)
from pinneapple_systems.time_series.synthetic import oscillator_transition


def test_legacy_transition():
    p,q = transition(DT)
    legacy_p,legacy_q = oscillator_transition(1.0,0.05,0.3,DT)
    np.testing.assert_allclose(p,legacy_p,atol=1e-14)
    np.testing.assert_allclose(q,legacy_q,atol=1e-14)
    assert np.linalg.eigvalsh(q).min()>0


def test_independent_covariance_subdivision_and_moments():
    result=study()
    assert max(result["quadrature_abs_error"].values())<1e-13
    assert max(result["semigroup_abs_error"].values())<1e-13
    np.testing.assert_allclose(result["analytic_mean"],result["sample_mean"],atol=.002)
    np.testing.assert_allclose(result["analytic_cov"],result["sample_cov"],atol=.0003)


def test_independent_joint_gaussian_conditioning():
    history=np.random.default_rng(23).normal(size=(1,32))
    origin=40
    times=np.arange(origin-31,origin+1)*DT
    mean=np.array([(phi(t) @ [1,0])[0] for t in times])
    covariance=np.empty((32,32))
    cross=np.empty((32,len(HORIZONS)))
    for i,t in enumerate(times):
        for j,u in enumerate(times):
            low,high=min(t,u),max(t,u)
            _,q=transition(low)
            covariance[i,j]=(q @ phi(high-low).T)[0,0]
        _,q=transition(t)
        for k,h in enumerate(HORIZONS):
            cross[i,k]=(q @ phi((origin+h)*DT-t).T)[0,0]
    future_mean=np.array([(phi((origin+h)*DT) @ [1,0])[0] for h in HORIZONS])
    truth=future_mean+(history-mean) @ np.linalg.solve(covariance+.01*np.eye(32),cross)
    np.testing.assert_allclose(conditional_mean(history,.1,np.array([[0,origin]])),truth,atol=1e-12)


def test_causal_group_split():
    data=generate(100)
    assert data["state"].shape==(20,100,2)
    np.testing.assert_allclose(data["noise_scale"], .1*data["state"][:12,:,0].std())
    assert not set(data["train"]) & set(data["locked"])
    x,y,origin=windows(data["obs"],data["locked"])
    g,t=origin[0]
    np.testing.assert_array_equal(x[0],data["obs"][g,t-31:t+1])
    np.testing.assert_array_equal(y[0],data["obs"][g,t+np.asarray(HORIZONS)])
