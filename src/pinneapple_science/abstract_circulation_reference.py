"""Pure dimensionless vector-calculus line-integral quadrature reference.

No electromagnetic device, current source, physical units or equipment application.
"""
from __future__ import annotations

import numpy as np

SEED=12817
LEVELS=(16,32,64,128)


def vertices(center,axes,angle,n):
    """Abstract ellipse polygon, counterclockwise."""
    t=np.arange(n)*2*np.pi/n
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return np.asarray(center)+np.column_stack([axes[0]*np.cos(t),axes[1]*np.sin(t)]) @ rot.T


def vector_field(points,a,b):
    """Dimensionless polynomial (P,Q)=(-y,x)(a+b(x²+y²))."""
    x,y=np.moveaxis(np.asarray(points),-1,0)
    f=a+b*(x*x+y*y)
    return np.stack([-y*f,x*f],axis=-1)


def line_integral(poly,a,b):
    """Two-point Gaussian integration along every straight polygon edge."""
    p=np.asarray(poly)
    edge=np.roll(p,-1,axis=0)-p
    q=(.5-np.sqrt(1/12),.5+np.sqrt(1/12))
    return float(sum(np.sum(vector_field(p+t*edge,a,b)*edge)/2 for t in q))


def polygon_green(poly,a,b):
    """Independent exact signed area and second moments via shoelace formulas."""
    p=np.asarray(poly)
    q=np.roll(p,-1,axis=0)
    cross=p[:,0]*q[:,1]-q[:,0]*p[:,1]
    area=.5*cross.sum()
    second=np.sum(cross*(np.sum(p*p,axis=1)+np.sum(p*q,axis=1)+np.sum(q*q,axis=1)))/12
    return float(2*a*area+4*b*second)


def ellipse_exact(center,axes,a,b):
    """Closed-form exact smooth-ellipse integral by integrating polynomial curl."""
    area=np.pi*axes[0]*axes[1]
    radial_moment=area*(np.asarray(center) @ np.asarray(center)+(axes[0]**2+axes[1]**2)/4)
    return float(2*a*area+4*b*radial_moment)


def generate():
    rng=np.random.default_rng(SEED)
    params=np.column_stack([rng.uniform(-.3,.3,(20,2)),rng.uniform(.6,1.5,(20,2)),
                            rng.uniform(0,np.pi,20),rng.uniform(.4,1.2,20),rng.uniform(.1,.7,20)])
    values,errors,green,reverse=[],[],[],[]
    all_poly={n:[] for n in LEVELS}
    for row in params:
        center,axes,angle,a,b=row[:2],row[2:4],row[4],row[5],row[6]
        truth=ellipse_exact(center,axes,a,b)
        v,e,g,r=[],[],[],[]
        for n in LEVELS:
            poly=vertices(center,axes,angle,n)
            all_poly[n].append(poly)
            numerical=line_integral(poly,a,b)
            v.append(numerical)
            e.append(abs(numerical-truth)/abs(truth))
            g.append(abs(numerical-polygon_green(poly,a,b)))
            r.append(abs(numerical+line_integral(poly[::-1],a,b)))
        values.append(v)
        errors.append(e)
        green.append(g)
        reverse.append(r)
    return dict(params=params,levels=np.asarray(LEVELS),values=np.asarray(values),
                relative_error=np.asarray(errors),green_error=np.asarray(green),orientation_error=np.asarray(reverse),
                **{f"vertices_{n}":np.asarray(polys) for n,polys in all_poly.items()})
