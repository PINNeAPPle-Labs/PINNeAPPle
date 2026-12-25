"""Dimensionless abstract exponential identifiability companion.

No physical chemistry, material, temperature scale, rate calibration or applied interpretation.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp

SEED = 12017
NOISE = 0.015
TIMES = np.array([0.15, 0.4, 0.8, 1.4, 2.2])
COORDS = np.array([0.1, 0.8, 0.45, 1.1])
GROUPS = {"train":np.arange(12),"dev":np.arange(12,16),"locked":np.arange(16,20)}


def response(theta, coordinate, t):
    """Abstract bounded scalar response of two dimensionless coefficients."""
    a,b=np.moveaxis(np.asarray(theta),-1,0)
    return -np.expm1(-np.exp(a-b*coordinate)*t)


def independent_response(theta, coordinate, times):
    """Numerical IVP control for the dimensionless mathematical curve."""
    a,b=theta
    lam=np.exp(a-b*coordinate)
    result=solve_ivp(lambda time,y:lam*(1-y),(0,float(max(times))),[0.0],
                     method="DOP853",t_eval=times,rtol=2e-12,atol=2e-13)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[0]


def sensitivity(theta, coordinates, times=TIMES):
    a,b=theta
    x=np.asarray(coordinates)[:,None]
    t=np.asarray(times)[None,:]
    u=np.exp(a-b*x)*t
    v=u*np.exp(-u)
    return np.stack([v,-x*v],axis=-1).reshape(-1,2)


def study():
    theta=np.array([0.4,0.7])
    pair=theta+np.array([0.1,1.0])*0.2
    one=np.linalg.svd(sensitivity(theta,COORDS[:1]),compute_uv=False)
    two=np.linalg.svd(sensitivity(theta,COORDS[:2]),compute_uv=False)
    exact=response(theta,COORDS[2],TIMES)
    numeric=independent_response(theta,COORDS[2],TIMES)
    return {"one_singular_values":one.tolist(),"two_singular_values":two.tolist(),
            "ridge_pair_max_error":float(np.max(np.abs(response(theta,COORDS[0],TIMES)
                                                    -response(pair,COORDS[0],TIMES)))),
            "ridge_pair_other_coordinate_difference":float(np.max(np.abs(response(theta,COORDS[2],TIMES)
                                                                        -response(pair,COORDS[2],TIMES)))),
            "independent_ivp_max_error":float(np.max(np.abs(exact-numeric)))}


def generate():
    rng=np.random.default_rng(SEED)
    theta=rng.uniform([-0.65,0.15],[0.75,1.25],size=(20,2))
    clean=np.stack([[response(p,x,TIMES) for x in COORDS] for p in theta])
    observed=clean+rng.normal(0,NOISE,size=clean.shape)
    return dict(theta=theta,clean=clean,observed=observed,coordinates=COORDS,times=TIMES,
                noise=NOISE,**GROUPS)


def prior_from_train(theta):
    """Moment prior learned solely from synthetic training truths; fixed regularization."""
    p=np.asarray(theta)
    if p.shape!=(12,2):
        raise ValueError("exact training-only parameter matrix required")
    return p.mean(0),np.cov(p,rowvar=False)+0.04*np.eye(2)


def posterior(observed,ncoords,prior_mean,prior_cov,*,points=121):
    """Grid quadrature of normalized synthetic posterior; one-coordinate ridge remains."""
    if ncoords not in (1,2) or np.asarray(observed).shape!=(ncoords,len(TIMES)):
        raise ValueError("calibration dimensions mismatch")
    a,b=np.meshgrid(np.linspace(-1,1,points),np.linspace(0,1.5,points),indexing="ij")
    grid=np.stack([a.ravel(),b.ravel()],axis=-1)
    delta=grid-prior_mean
    prior=-0.5*np.einsum("ni,ij,nj->n",delta,np.linalg.inv(prior_cov),delta)
    pred=response(grid[:,None,None,:],COORDS[None,:ncoords,None],TIMES[None,None,:])
    logw=prior-0.5*np.sum(((pred-observed)/NOISE)**2,axis=(1,2))
    w=np.exp(logw-logsumexp(logw))
    if not np.isfinite(w).all() or not np.isclose(w.sum(),1):
        raise ValueError("posterior normalization failure")
    means=w @ grid
    dx=grid-means
    cov=(dx*w[:,None]).T @ dx
    future=response(grid[:,None,None,:],COORDS[None,2:,None],TIMES[None,None,:])
    fm=np.einsum("n,nij->ij",w,future)
    variance=np.einsum("n,nij->ij",w,(future-fm)**2)+NOISE**2
    return {"mean":means,"cov":cov,"pred":fm,"pred_sd":np.sqrt(variance),
            "effective_grid_points":float(1/np.sum(w*w))}
