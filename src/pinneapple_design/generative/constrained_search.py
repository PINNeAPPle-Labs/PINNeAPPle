"""Deterministic, constraint-aware sequential design ranking for bounded CAD/FEA studies.

Recommendations are surrogate-guided experiments, not accepted designs. The caller
must evaluate actual geometry and physics and enforce all independent gates.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

@dataclass(frozen=True)
class CandidateRanking:
    indices: np.ndarray
    predicted_objective: np.ndarray
    predicted_constraint: np.ndarray
    feasibility_probability: np.ndarray
    acquisition: np.ndarray


def _posterior(X, y, C, lengthscale, noise):
    """Standardized RBF GP with conservative fixed lengthscale and nugget."""
    mean=float(np.mean(y)); scale=max(float(np.std(y)),1e-9)
    def kernel(a,b):
        distance=((a[:,None,:]-b[None,:,:])**2).sum(2)
        return np.exp(-distance/(2*lengthscale**2))
    K=kernel(X,X)+np.eye(len(X))*noise
    fact=cho_factor(K,lower=True,check_finite=True)
    cross=kernel(C,X)
    mu=mean+scale*(cross@cho_solve(fact,(y-mean)/scale))
    var=np.maximum(1-np.einsum('ij,ji->i',cross,cho_solve(fact,cross.T)),noise)
    return mu,scale*np.sqrt(var)


def rank_candidates(samples, objectives, constraints, candidates, bounds, *, upper_limit=0., lengthscale=.6, noise=.02, exploration=.05):
    """Maximize measured scalar objective with a scalar upper-bound constraint.

    Parameters are normalized by finite bounds. Objectives may contain NaNs when
    only the constraint was measured (e.g. CAD mass exceeded the cap); they do
    not masquerade as physical results. Constraints must be finite. At least two
    finite objective values and a measured feasible value are required. Return
    descending expected-improvement × probability-of-feasibility score. Repeated
    points receive score -inf. No candidate is claimed to satisfy actual gates.
    """
    x=np.asarray(samples,dtype=float); y=np.asarray(objectives,dtype=float); g=np.asarray(constraints,dtype=float)
    c=np.asarray(candidates,dtype=float); b=np.asarray(bounds,dtype=float)
    if x.ndim!=2 or c.ndim!=2 or x.shape[1]!=c.shape[1] or b.shape!=(x.shape[1],2) or len(x)!=len(y) or len(x)!=len(g) or y.ndim!=1 or g.ndim!=1 or not len(c):raise ValueError('invalid shapes')
    vals=[x,c,b,g]
    if not all(np.isfinite(v).all() for v in vals) or np.isinf(y).any() or not np.isfinite([upper_limit,lengthscale,noise,exploration]).all() or lengthscale<=0 or noise<=0 or exploration<0 or np.any(b[:,1]<=b[:,0]):raise ValueError('invalid finite values or bounds')
    lo=b[:,0]; span=b[:,1]-lo
    x=(x-lo)/span;c=(c-lo)/span
    if np.any(x<0) or np.any(x>1) or np.any(c<0) or np.any(c>1):raise ValueError('samples outside bounds')
    present=np.isfinite(y)
    feasible=present&(g<=upper_limit)
    if sum(present)<2 or not np.any(feasible):raise ValueError('need two objective measurements and one feasible objective')
    mu,sd=_posterior(x[present],y[present],c,lengthscale,noise)
    mg,sg=_posterior(x,g,c,lengthscale,noise)
    pf=ndtr((upper_limit-mg)/sg)
    improvement=mu-max(y[feasible])-exploration*max(float(np.std(y[present])),1e-9)
    z=improvement/sd
    ei=np.maximum(improvement*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi),0)
    score=ei*pf
    score[np.any(np.max(np.abs(c[:,None,:]-x[None,:,:]),axis=2)<1e-10,axis=1)]=-np.inf
    order=np.argsort(-score,kind='stable')
    return CandidateRanking(order,mu,mg,pf,score)

@dataclass(frozen=True)
class ModalAllocation:
    thickness: np.ndarray
    relative_change: np.ndarray
    stiffness_gain_by_mode: np.ndarray
    volume_proxy_change: float


def allocate_modal_material(energy_fractions, material_volumes, thickness, relative_bounds, *, volume_proxy_limit=0.):
    """Allocate grouped material using a local first-order max-min modal energy model.

    Each row contains the measured elastic strain-energy fractions of a mode, one
    column per modifiable material group. Unassigned/frozen energy is allowed.
    The objective maximizes the minimum predicted relative modal stiffness gain
    over the supplied modes, subject to the linearized material-volume budget
    and group-wise relative thickness bounds. This is a proposal, NOT a nonlinear
    topology solution or frequency guarantee; geometry, mass, remeshing, contact,
    mode tracking, stress, buckling and physical gates must be reevaluated.
    """
    from scipy.optimize import linprog
    e=np.asarray(energy_fractions,dtype=float);v=np.asarray(material_volumes,dtype=float)
    t=np.asarray(thickness,dtype=float);b=np.asarray(relative_bounds,dtype=float)
    if e.ndim!=2 or not e.shape[0] or not e.shape[1] or v.shape!=(e.shape[1],) or t.shape!=v.shape or b.shape!=(len(v),2):raise ValueError('invalid modal allocation shapes')
    if not all(np.isfinite(x).all() for x in (e,v,t,b)) or not np.isfinite(volume_proxy_limit) or np.any(e<0) or np.any(e.sum(1)>1+1e-8) or np.any(v<=0) or np.any(t<=0) or np.any(b[:,0]<=-1) or np.any(b[:,0]>b[:,1]):raise ValueError('invalid allocation inputs')
    w=v/v.sum(); n=len(v)
    cons=np.vstack([np.column_stack([-e,np.ones(len(e))]),np.r_[w,0.]])
    result=linprog(np.r_[np.zeros(n),-1.],A_ub=cons,b_ub=np.r_[np.zeros(len(e)),volume_proxy_limit],bounds=[tuple(q) for q in b]+[(None,None)],method='highs')
    if not result.success:raise ValueError('modal allocation infeasible: '+result.message)
    delta=result.x[:n]
    return ModalAllocation(t*(1+delta),delta,e@delta,float(w@delta))
