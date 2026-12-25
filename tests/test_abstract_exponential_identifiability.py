"""Independent abstract identifiability and uncertainty checks."""
import numpy as np
import pytest

from pinneapple_analysis.inverse_problems.abstract_exponential_identifiability import (
    COORDS,
    GROUPS,
    TIMES,
    generate,
    independent_response,
    posterior,
    prior_from_train,
    response,
    study,
)


def test_exact_ridge_and_independent_ivp():
    result=study()
    assert result["ridge_pair_max_error"]<1e-12
    assert result["ridge_pair_other_coordinate_difference"]>0.001
    assert result["one_singular_values"][1]<1e-12
    assert result["two_singular_values"][1]>0.001
    assert result["independent_ivp_max_error"]<1e-9
    np.testing.assert_allclose(response([.2,.4],.3,TIMES),independent_response([.2,.4],.3,TIMES),atol=1e-10)


def test_grouped_posterior():
    d=generate()
    assert len(set(GROUPS["train"]) | set(GROUPS["dev"]) | set(GROUPS["locked"]))==20
    assert not set(GROUPS["train"]) & set(GROUPS["locked"])
    mean,cov=prior_from_train(d["theta"][GROUPS["train"]])
    one=posterior(d["observed"][0,:1],1,mean,cov)
    two=posterior(d["observed"][0,:2],2,mean,cov)
    assert np.linalg.det(two["cov"])<np.linalg.det(one["cov"])
    assert np.all(two["pred_sd"]>0)
    assert np.all((two["pred"]>=0)&(two["pred"]<=1))
    with pytest.raises(ValueError):
        prior_from_train(d["theta"])
    with pytest.raises(ValueError):
        posterior(d["observed"][0],2,mean,cov)


def test_grid_refinement():
    d=generate()
    m,c=prior_from_train(d["theta"][GROUPS["train"]])
    fine=posterior(d["observed"][0,:2],2,m,c,points=241)
    med=posterior(d["observed"][0,:2],2,m,c,points=121)
    np.testing.assert_allclose(med["mean"],fine["mean"],atol=.02)
    assert len(COORDS)==4
