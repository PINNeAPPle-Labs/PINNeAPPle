"""Civil indicative five-zone RH lining surface with off-axis local thermal columns.

No vacuum equipment engineering, vessel process operations, chemistry or wear-life qualification.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bof_lining_reference import columns
from .geometry import cell_mesh
from .presets import get

SEED=15017


def surface(radial=1.,axial=1.,resolution=1):
    """Original conceptual vessel and separate off-axis leg surfaces; not solid assembly CAD."""
    spec,_=get("rh_degasser")
    vertices,faces,areas,centers,zoneid,thickness,local_angles=[],[],[],[],[],[],[]
    exact_area=[]
    for i,z in enumerate(spec.zones):
        profile=np.asarray(z.profile)*np.array([radial,axial])
        exact_area.append(float(np.sum(np.pi*(profile[:-1,0]+profile[1:,0])*
                                       np.linalg.norm(np.diff(profile,axis=0),axis=1))))
        center=tuple(radial*np.asarray(z.center))
        zone=replace(z,profile=tuple(map(tuple,profile)),center=center,
                     n_rows=z.n_rows*resolution,n_sectors=z.n_sectors*resolution)
        v,f=cell_mesh(zone)
        tri=v[f]
        area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).reshape(-1,2).sum(1)
        if np.any(area<=0):
            raise ValueError("degenerate surface cell")
        faces.append(f+sum(len(x) for x in vertices))
        vertices.append(v)
        areas.append(area)
        c=v.reshape(-1,4,3).mean(axis=1)
        centers.append(c)
        local_angles.append(np.arctan2(-(c[:,2]-center[1]),c[:,0]-center[0]))
        zoneid.append(np.full(len(area),i))
        thickness.append(np.full(len(area),z.e0/1000))
    return dict(vertices=np.concatenate(vertices),faces=np.concatenate(faces),area=np.concatenate(areas),
                centers=np.concatenate(centers),zone=np.concatenate(zoneid),thickness=np.concatenate(thickness),
                local_angle=np.concatenate(local_angles),exact_zone_area=np.asarray(exact_area))


def study():
    geometry=[]
    for r in (1,2,4):
        s=surface(resolution=r)
        measured=np.bincount(s["zone"],weights=s["area"])
        exact=s["exact_zone_area"]
        relative=np.abs(measured-exact)/exact
        geometry.append(dict(resolution=r,zone_relative_area_error=relative.tolist(),
                             total_relative_area_error=float(abs(measured.sum()-exact.sum())/exact.sum())))
    tref=[]
    for nwork in (4,8,16,32):
        x=columns(np.array([.21]),np.array([500.]),nwork=nwork,nback=nwork//2,steps=192)
        tref.append(dict(nwork=nwork,stored=float(x["stored"][0]),outer=float(x["temperature"][0,-1]),
                         energy=float(x["residual"].max())))
    timeref=[]
    for steps in (48,96,192,384):
        x=columns(np.array([.21]),np.array([500.]),nwork=16,nback=8,steps=steps)
        timeref.append(dict(steps=steps,stored=float(x["stored"][0]),outer=float(x["temperature"][0,-1]),
                            energy=float(x["residual"].max())))
    steady=columns(np.array([.21]),np.array([500.]),nwork=16,nback=8,steps=400,duration=5e7,constant=True)
    q=200/(1/16+.21/1.7+.15/.8+1/8)
    outer_exact=300+q*(1/8+.15/16/.8)
    equilibrium=columns(np.array([.21]),np.array([300.]),steps=8)
    return dict(geometry=geometry,spatial=tref,temporal=timeref,
                steady_outer_error=float(abs(steady["temperature"][0,-1]-outer_exact)),
                equilibrium_error=float(np.max(np.abs(equilibrium["temperature"]-300))))


def case(parameters):
    radial,axial,scale,hot,wear_amplitude,phase=np.asarray(parameters)
    s=surface(radial,axial)
    c=s["centers"]
    y=(c[:,1]-c[:,1].min())/np.ptp(c[:,1])
    angle=s["local_angle"]
    # Generic illustrative zone contrast, deliberately unrelated to real metallurgical operation.
    weights=np.array([1.0,.8,.9,1.05,.95])[s["zone"]]
    exposure=300+(hot-300)*weights*(.72+.15*np.cos(angle-phase)+.1*y)
    wear=wear_amplitude*weights*(.58+.18*np.cos(angle-phase)+.17*y)
    remaining=scale*s["thickness"]-wear
    if np.any(remaining<=0):
        raise ValueError("nonpositive layer")
    thermal=columns(remaining,exposure)
    return {**s,**thermal,"remaining":remaining,"wear":wear,"exposure":exposure,"parameters":np.asarray(parameters)}
