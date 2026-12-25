"""Civil low-temperature laboratory pin-fin identifiability reference."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import logsumexp

SEED=12217
GROUPS={"train":np.arange(12),"dev":np.arange(12,16),"locked":np.arange(16,20)}
CAL=np.array([.2,.4,.6,.8,1.])
HOLD=np.array([.1,.3,.5,.7,.9])
TEMP_NOISE=.5
FLUX_NOISE=.012


def analytic(h,k,d,length,tbase,tair,s):
    """Uniform cylinder with prescribed base and convective tip, SI units."""
    a=np.pi*d*d/4
    p=np.pi*d
    m=np.sqrt(h*p/(k*a))
    beta=h/(m*k)
    denominator=np.cosh(m*length)+beta*np.sinh(m*length)
    t=tair+(tbase-tair)*(np.cosh(m*length*(1-s))+beta*np.sinh(m*length*(1-s)))/denominator
    q=k*a*m*(tbase-tair)*(np.sinh(m*length)+beta*np.cosh(m*length))/denominator
    return t,q


def native(h,k,d,length,tbase,tair,n=256):
    """Nodal finite volumes, base half-cell and convective tip; direct energy balance."""
    if n<4:
        raise ValueError("at least four cells required")
    dx=length/n
    a=np.pi*d*d/4
    p=np.pi*d
    g=k*a/dx
    c=h*p*dx
    rhs=np.zeros(n)
    rhs[0]=g*(tbase-tair)
    ab=np.zeros((3,n))
    ab[0,1:]=-g
    ab[2,:-1]=-g
    ab[1]=2*g+c
    ab[1,-1]=g+c/2+h*a
    theta=np.r_[tbase-tair,solve_banded((1,1),ab,rhs)]
    q=g*(theta[0]-theta[1])+c*theta[0]/2
    side=c*(theta[0]/2+theta[1:-1].sum()+theta[-1]/2)
    tip=h*a*theta[-1]
    return np.linspace(0,1,n+1),theta+tair,q,float(abs(q-side-tip)/max(abs(q),1e-15))


def study():
    h,k,d,length,tbase,tair=25.,16.,.005,.05,80.,25.
    rows=[]
    for n in (16,32,64,128,256):
        s,t,q,balance=native(h,k,d,length,tbase,tair,n)
        truth,qref=analytic(h,k,d,length,tbase,tair,s)
        rows.append({"cells":n,"temp_rmse":float(np.sqrt(np.mean((t-truth)**2))),
                     "flux_relative":float(abs(q-qref)/qref),"energy_residual":balance})
    t,q=analytic(h,k,d,length,tbase,tair,CAL)
    t2,q2=analytic(2*h,2*k,d,length,tbase,tair,CAL)
    return {"mesh":rows,"scaled_temperature_max_delta":float(np.max(np.abs(t-t2))),
            "scaled_flux_ratio":float(q2/q)}


def generate():
    rng=np.random.default_rng(SEED)
    h=rng.uniform(15,40,20)
    k=rng.uniform(12,28,20)
    d=rng.uniform(.004,.006,20)
    length=rng.uniform(.04,.06,20)
    tbase=rng.uniform(55,85,20)
    tair=rng.uniform(20,28,20)
    geometry=np.column_stack([d,length,tbase,tair])
    theta=np.log(np.column_stack([h,k]))
    fields,cal,hold,flux,balance=[],[],[],[],[]
    for i in range(20):
        s,t,q,b=native(h[i],k[i],*geometry[i])
        fields.append(t)
        cal.append(np.interp(CAL,s,t))
        hold.append(np.interp(HOLD,s,t))
        flux.append(q)
        balance.append(b)
    fields,cal,hold,flux=map(np.asarray,(fields,cal,hold,flux))
    return dict(theta=theta,geometry=geometry,coordinate=s,field=fields,calibration=cal+rng.normal(0,TEMP_NOISE,cal.shape),
                holdout=hold+rng.normal(0,TEMP_NOISE,hold.shape),flux_observed=flux+rng.normal(0,FLUX_NOISE,20),
                flux_holdout=flux+rng.normal(0,FLUX_NOISE,20),flux_true=flux,balance=np.asarray(balance),**GROUPS)


def train_prior(theta):
    if np.asarray(theta).shape!=(12,2):
        raise ValueError("exact train group required")
    return theta.mean(0),np.cov(theta,rowvar=False)+.03*np.eye(2)


def posterior(cal,flux,geometry,mean,cov,mode,*,known_k=None,points=121):
    if mode not in ("h_known_k","hk_temp","hk_flux"):
        raise ValueError("unknown inference mode")
    if mode=="h_known_k":
        if known_k is None or known_k<=0:
            raise ValueError("known conductivity required")
        grid=np.column_stack([np.linspace(np.log(10),np.log(60),points),np.full(points,np.log(known_k))])
    else:
        a,b=np.meshgrid(np.linspace(np.log(10),np.log(60),points),
                        np.linspace(np.log(8),np.log(40),points),indexing="ij")
        grid=np.column_stack([a.ravel(),b.ravel()])
    delta=grid-mean
    logw=-.5*np.einsum("ni,ij,nj->n",delta,np.linalg.inv(cov),delta)
    h,k=np.exp(grid).T
    t,q=analytic(h[:,None],k[:,None],*geometry,CAL)
    logw-=.5*np.sum(((t-cal)/TEMP_NOISE)**2,axis=1)
    q=q[:,0]
    if mode=="hk_flux":
        logw-=.5*((q-flux)/FLUX_NOISE)**2
    w=np.exp(logw-logsumexp(logw))
    estimate=w @ grid
    dx=grid-estimate
    posterior_cov=(dx*w[:,None]).T @ dx
    pred,_=analytic(h[:,None],k[:,None],*geometry,HOLD)
    p=w @ pred
    pstd=np.sqrt(w @ ((pred-p)**2)+TEMP_NOISE**2)
    fq=w @ q
    fqstd=np.sqrt(w @ ((q-fq)**2)+FLUX_NOISE**2)
    return dict(mean=estimate,cov=posterior_cov,pred=np.r_[p,fq],sd=np.r_[pstd,fqstd])
