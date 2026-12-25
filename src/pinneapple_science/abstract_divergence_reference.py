"""Pure dimensionless three-dimensional divergence-theorem quadrature."""
from __future__ import annotations

import numpy as np

SEED=13817
LEVELS=(4,8,16,32)


def f(x,y,z,c):
    a,b,d,e,g,h=c
    return (a*x**3+b*x*y*y,d*y**3+e*y*z*z,g*z**3+h*z*x*x)


def divergence(x,y,z,c):
    a,b,d,e,g,h=c
    return (3*a+h)*x*x+(3*d+b)*y*y+(3*g+e)*z*z


def exact(bounds,c):
    """Independent analytic volume moments of a polynomial on a box."""
    lo,hi=np.asarray(bounds)
    w=hi-lo
    moments=(hi**3-lo**3)/3
    a,b,d,e,g,h=c
    return float((3*a+h)*moments[0]*w[1]*w[2]+(3*d+b)*moments[1]*w[0]*w[2]
                 +(3*g+e)*moments[2]*w[0]*w[1])


def volume(bounds,c,n):
    lo,hi=np.asarray(bounds)
    spacing=(hi-lo)/n
    mid=[lo[i]+(np.arange(n)+.5)*spacing[i] for i in range(3)]
    x,y,z=np.meshgrid(*mid,indexing="ij")
    return float(np.sum(divergence(x,y,z,c))*np.prod(spacing))


def surface(bounds,c,n):
    """Independent signed face integrals from vector component evaluation."""
    lo,hi=np.asarray(bounds)
    spacing=(hi-lo)/n
    mid=[lo[i]+(np.arange(n)+.5)*spacing[i] for i in range(3)]
    total=0.
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        grids=np.meshgrid(mid[other[0]],mid[other[1]],indexing="ij")
        for face,sign in ((lo,-1),(hi,1)):
            point=[None]*3
            point[axis]=np.full_like(grids[0],face[axis])
            point[other[0]],point[other[1]]=grids
            total+=sign*np.sum(f(*point,c)[axis])*spacing[other[0]]*spacing[other[1]]
    return float(total)


def generate():
    rng=np.random.default_rng(SEED)
    lo=rng.uniform(-.6,.1,(20,3))
    hi=lo+rng.uniform(.5,1.5,(20,3))
    bounds=np.stack([lo,hi],axis=1)
    coefficients=rng.uniform(.2,1.2,(20,6))
    exact_values=np.array([exact(b,c) for b,c in zip(bounds,coefficients,strict=True)])
    volumes=np.array([[volume(b,c,n) for n in LEVELS] for b,c in zip(bounds,coefficients,strict=True)])
    surfaces=np.array([[surface(b,c,n) for n in LEVELS] for b,c in zip(bounds,coefficients,strict=True)])
    return dict(bounds=bounds,coefficients=coefficients,levels=np.array(LEVELS),
                exact=exact_values,volume=volumes,surface=surfaces,
                volume_relative_error=np.abs(volumes-exact_values[:,None])/exact_values[:,None],
                surface_relative_error=np.abs(surfaces-exact_values[:,None])/exact_values[:,None],
                theorem_residual=np.abs(surfaces-volumes)/exact_values[:,None])
