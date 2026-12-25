"""Civil BOF indicative lining surface and local multilayer thermal columns.

No process chemistry, operational recipes, calibrated wear life or plant safety claims.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .geometry import cell_mesh
from .presets import get

SEED=14817
ZONE_NAMES=("fundo","barril_inferior","linha_escoria","barril_superior","cone","boca")


def surface(radial=1.,axial=1.,resolution=1):
    """Existing indicative six-zone vessel profile, actual triangulated surface."""
    spec,_=get("bof_converter")
    vertices,faces,areas,centers,zoneid,thickness=[],[],[],[],[],[]
    exact_area=0.
    for i,z in enumerate(spec.zones):
        profile=np.asarray(z.profile)*np.array([radial,axial])
        exact_area+=float(np.sum(np.pi*(profile[:-1,0]+profile[1:,0])*np.linalg.norm(np.diff(profile,axis=0),axis=1)))
        zone=replace(z,profile=tuple(map(tuple,profile)),n_rows=z.n_rows*resolution,n_sectors=z.n_sectors*resolution)
        v,f=cell_mesh(zone)
        tri=v[f]
        a=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).reshape(-1,2).sum(1)
        if np.any(a<=0):
            raise ValueError("degenerate surface cell")
        faces.append(f+sum(len(x) for x in vertices))
        vertices.append(v)
        areas.append(a)
        centers.append(v.reshape(-1,4,3).mean(1))
        zoneid.append(np.full(len(a),i))
        thickness.append(np.full(len(a),z.e0/1000))
    return dict(vertices=np.concatenate(vertices),faces=np.concatenate(faces),area=np.concatenate(areas),
                centers=np.concatenate(centers),zone=np.concatenate(zoneid),thickness=np.concatenate(thickness),
                exact_area=exact_area)


def thomas(lower,diag,upper,rhs):
    """Independent batched tridiagonal implicit solve along through-thickness axis."""
    b=diag.copy()
    d=rhs.copy()
    for j in range(1,b.shape[1]):
        ratio=lower[:,j-1]/b[:,j-1]
        b[:,j]-=ratio*upper[:,j-1]
        d[:,j]-=ratio*d[:,j-1]
    out=np.empty_like(d)
    out[:,-1]=d[:,-1]/b[:,-1]
    for j in range(b.shape[1]-2,-1,-1):
        out[:,j]=(d[:,j]-upper[:,j]*out[:,j+1])/b[:,j]
    return out


def columns(working,exposure,*,nwork=8,nback=4,steps=96,duration=86400.,constant=False):
    """Fixed local planar columns, prescribed generic thermal exposure; no lateral heat or chemistry."""
    w=np.asarray(working,dtype=float)
    hot=np.asarray(exposure,dtype=float)
    if w.ndim!=1 or hot.shape!=w.shape or np.any(w<=0) or min(nwork,nback,steps)<1:
        raise ValueError("invalid local columns")
    n=len(w)
    dx=np.column_stack([np.repeat(w[:,None]/nwork,nwork,axis=1),np.full((n,nback),.15/nback)])
    k=np.r_[np.full(nwork,1.7),np.full(nback,.8)]
    cap=dx*np.r_[np.full(nwork,2.1e6),np.full(nback,1.4e6)]
    conductance=1/(dx[:,:-1]/(2*k[:-1])+dx[:,1:]/(2*k[1:]))
    ghot=1/(1/16+dx[:,0]/(2*k[0]))
    gcold=1/(1/8+dx[:,-1]/(2*k[-1]))
    dt=duration/steps
    diag=cap/dt
    diag[:,:-1]+=conductance
    diag[:,1:]+=conductance
    diag[:,0]+=ghot
    diag[:,-1]+=gcold
    t=np.full_like(dx,300.)
    initial=(cap*t).sum(1)
    ein=np.zeros(n)
    eout=np.zeros(n)
    max_residual=0.
    for j in range(steps):
        prescribed=hot if constant else 300+(hot-300)*(.6+.4*np.sin(np.pi*(j+.5)/steps))
        rhs=cap*t/dt
        rhs[:,0]+=ghot*prescribed
        rhs[:,-1]+=gcold*300
        new=thomas(-conductance,diag,-conductance,rhs)
        inward=dt*ghot*(prescribed-new[:,0])
        outward=dt*gcold*(new[:,-1]-300)
        change=np.sum(cap*(new-t),axis=1)
        max_residual=max(max_residual,float(np.max(np.abs(change-inward+outward)/np.maximum(np.abs(inward)+np.abs(outward),1.))))
        ein+=inward
        eout+=outward
        t=new
    stored=(cap*t).sum(1)-initial
    residual=np.abs(stored-ein+eout)/np.maximum(np.abs(ein)+np.abs(eout),1.)
    return dict(temperature=t,stored=stored,heat_in=ein,heat_out=eout,residual=residual,
                max_step_residual=max_residual,depth=np.cumsum(dx,axis=1)-dx/2)


def study():
    geom=[]
    for r in (1,2,4):
        s=surface(resolution=r)
        geom.append(dict(resolution=r,area=float(s["area"].sum()),relative_error=float(abs(s["area"].sum()-s["exact_area"])/s["exact_area"])))
    spatial=[]
    for n in (4,8,16,32):
        x=columns(np.array([.65]),np.array([600.]),nwork=n,nback=n//2,steps=192)
        spatial.append(dict(nwork=n,stored=float(x["stored"][0]),outer=float(x["temperature"][0,-1]),
                            energy=float(x["residual"].max())))
    temporal=[]
    for n in (48,96,192,384):
        x=columns(np.array([.65]),np.array([600.]),nwork=16,nback=8,steps=n)
        temporal.append(dict(steps=n,stored=float(x["stored"][0]),outer=float(x["temperature"][0,-1]),
                             energy=float(x["residual"].max())))
    equilibrium=columns(np.array([.65]),np.array([300.]),steps=8)
    # Independent steady series-resistance solution of a long constant-exposure column.
    steady=columns(np.array([.65]),np.array([600.]),nwork=16,nback=8,steps=400,
                   duration=5e7,constant=True)
    q=300/(1/16+.65/1.7+.15/.8+1/8)
    outer_exact=300+q*(1/8+.15/16/.8)
    return dict(geometry=geom,spatial=spatial,temporal=temporal,
                steady_outer_error=float(abs(steady["temperature"][0,-1]-outer_exact)),
                equilibrium_error=float(np.max(np.abs(equilibrium["temperature"]-300))))


def case(parameters):
    radial,axial,scale,hot,wear_amplitude,phase=np.asarray(parameters)
    s=surface(radial,axial)
    c=s["centers"]
    angle=np.arctan2(-c[:,2],c[:,0])
    y=c[:,1]/max(c[:,1])
    exposure=hot*(.75+.18*np.cos(angle-phase)+.07*y)
    # Prescribed synthetic recession map, independent of the thermal solve. Not a life law.
    wear=wear_amplitude*(.55+.25*np.cos(angle-phase)+.2*y)
    remaining=scale*s["thickness"]-wear
    if np.any(remaining<=0):
        raise ValueError("nonpositive layer")
    thermal=columns(remaining,exposure)
    return {**s,**thermal,"remaining":remaining,"wear":wear,"exposure":exposure,"parameters":np.asarray(parameters)}
