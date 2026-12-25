"""Civil low-temperature rod: piecewise convection and unknown base boundary."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

SEED=12417
GROUPS={"train":np.arange(12),"dev":np.arange(12,16),"locked":np.arange(16,20)}
MODES=("h_field","base_bc")
CAL={"h_field":np.linspace(1/15,1,12),"base_bc":np.linspace(1/3,1,5)}
HOLD={"h_field":np.array([1/6,5/12,2/3,11/12]),"base_bc":np.array([5/12,7/12,3/4,11/12])}
NOISE={"h_field":.15,"base_bc":.3}


def transfer(h,k,d,segment):
    area=np.pi*d*d/4
    m=np.sqrt(4*h/(k*d))
    g=k*area*m
    c=np.cosh(m*segment)
    s=np.sinh(m*segment)
    return np.array([[c,-s/g],[-g*s,c]])


def analytic(h,k,d,length,tbase,tair,coordinates):
    """Exact piecewise constant wall film, continuity of T and conductive flux."""
    h=np.asarray(h)
    area=np.pi*d*d/4
    segment=length/len(h)
    mat=np.eye(2)
    for v in h:
        mat=transfer(v,k,d,segment) @ mat
    tip=h[-1]*area
    theta=tbase-tair
    q=(tip*mat[0,0]-mat[1,0])*theta/(mat[1,1]-tip*mat[0,1])
    vals=[]
    for s in coordinates:
        y=np.array([theta,q])
        zone=min(int(s*len(h)),len(h)-1)
        for v in h[:zone]:
            y=transfer(v,k,d,segment) @ y
        y=transfer(h[zone],k,d,length*s-zone*segment) @ y
        vals.append(y[0]+tair)
    return np.asarray(vals),q


def native(h,k,d,length,tbase,tair,n=256):
    """Finite-volume nodal solution; integrate piecewise h over exact cell halves."""
    h=np.asarray(h)
    if n%len(h):
        raise ValueError("mesh must align with zones")
    dx=length/n
    area=np.pi*d*d/4
    perimeter=np.pi*d
    segment_h=np.repeat(h,n//len(h))
    loss=perimeter*dx*np.r_[segment_h[0]/2,(segment_h[:-1]+segment_h[1:])/2,segment_h[-1]/2]
    g=k*area/dx
    ab=np.zeros((3,n))
    ab[0,1:]=-g
    ab[2,:-1]=-g
    ab[1]=2*g+loss[1:]
    ab[1,-1]=g+loss[-1]+h[-1]*area
    rhs=np.zeros(n)
    rhs[0]=g*(tbase-tair)
    theta=np.r_[tbase-tair,solve_banded((1,1),ab,rhs)]
    q=g*(theta[0]-theta[1])+loss[0]*theta[0]
    dissipated=loss @ theta+h[-1]*area*theta[-1]
    return np.linspace(0,1,n+1),theta+tair,q,float(abs(q-dissipated)/q)


def physical(mode,coeff,geometry):
    d,length,k,tbase,tair=geometry
    if mode=="h_field":
        return np.exp(coeff),k,d,length,tbase,tair
    return np.exp(coeff[:1]),k,d,length,tair+20*np.exp(coeff[1]),tair


def study():
    output={}
    for mode,h in (("h_field",[55.,35.,18.,30.]),("base_bc",[30.])):
        rows=[]
        for n in (16,32,64,128,256):
            x,t,q,e=native(h,200,.006,.12,80,22,n)
            t0,q0=analytic(h,200,.006,.12,80,22,x)
            rows.append(dict(cells=n,temperature_rmse=float(np.sqrt(np.mean((t-t0)**2))),
                             flux_relative=float(abs(q-q0)/q0),energy=e))
        output[mode]=rows
    return output


def generate():
    rng=np.random.default_rng(SEED)
    geom=np.column_stack([rng.uniform(.005,.007,20),rng.uniform(.09,.13,20),
                          rng.uniform(175,220,20),rng.uniform(65,90,20),rng.uniform(20,26,20)])
    output={"geometry":geom,**GROUPS}
    for mode in MODES:
        if mode=="h_field":
            coeff=np.log(rng.uniform(15,65,(20,4)))
        else:
            coeff=np.column_stack([np.log(rng.uniform(20,50,20)),np.log((geom[:,3]-geom[:,4])/20)])
        fields,cal,hold,flux,balance=[],[],[],[],[]
        for i in range(20):
            x,t,q,e=native(*physical(mode,coeff[i],geom[i]))
            fields.append(t)
            cal.append(np.interp(CAL[mode],x,t))
            hold.append(np.interp(HOLD[mode],x,t))
            flux.append(q)
            balance.append(e)
        fields,cal,hold,flux=map(np.asarray,(fields,cal,hold,flux))
        output.update({mode+"_coeff":coeff,mode+"_field":fields,mode+"_cal":cal+rng.normal(0,NOISE[mode],cal.shape),
                       mode+"_hold":hold+rng.normal(0,NOISE[mode],hold.shape),
                       mode+"_flux":flux,mode+"_energy":np.asarray(balance)})
    output["nodes_m"]=geom[:,1,None]*x
    output["connectivity"]=np.column_stack([np.arange(256),np.arange(1,257)])
    return output


def jacobian(function,point,step=1e-4):
    point=np.asarray(point)
    cols=[]
    for e in np.eye(len(point))*step:
        cols.append((function(point+e)-function(point-e))/(2*step))
    return np.stack(cols,axis=1)


def fit(mode,observed,geometry,prior_mean,prior_cov):
    """MAP bounded regularized fit; local Laplace covariance only."""
    chol=np.linalg.cholesky(prior_cov)
    def predict(coeff,coords):
        return analytic(*physical(mode,coeff,geometry),coords)[0]
    def residual(coeff):
        return np.r_[(predict(coeff,CAL[mode])-observed)/NOISE[mode],np.linalg.solve(chol,coeff-prior_mean)]
    lower=np.log([8]*4) if mode=="h_field" else np.log([8,.8])
    upper=np.log([100]*4) if mode=="h_field" else np.log([100,4.])
    opt=least_squares(residual,prior_mean,bounds=(lower,upper),xtol=1e-11,ftol=1e-11,gtol=1e-11)
    if not opt.success:
        raise RuntimeError(opt.message)
    covariance=np.linalg.inv(opt.jac.T @ opt.jac)
    j=jacobian(lambda p:predict(p,HOLD[mode]),opt.x)
    sd=np.sqrt(np.einsum("ij,jk,ik->i",j,covariance,j)+NOISE[mode]**2)
    data_j=jacobian(lambda p:predict(p,CAL[mode])/NOISE[mode],opt.x)
    return opt.x,covariance,predict(opt.x,HOLD[mode]),sd,np.linalg.svd(data_j,compute_uv=False)
