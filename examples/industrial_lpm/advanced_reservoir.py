"""Synthetic corner-point waterflood using actual OPM Flow.

No Cartesian fallback. EGRID pillars, ZCORN and fully active topology must
match the generated deck before native restart fields become LPM labels.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import numpy as np

from .industrial_geometry import reservoir_geometry, validate_hex

CASE_NAME="oil_reservoir_corner_point"
SHAPE=(12,8,5)
TOP=1700.
DAYS=(15.,30.,60.)


def eclipse_geometry(grid):
    """Eclipse COORD and ZCORN from actual structured geological vertices."""
    nx,ny,nz=np.asarray(grid.shape[:3])-1
    z=grid[...,2]+TOP
    coord=np.empty((ny+1,nx+1,6));lo=float(z.min()-1);hi=float(z.max()+1)
    coord[...,:2]=grid[:,:,0,:2].transpose(1,0,2);coord[...,2]=lo
    coord[...,3:5]=coord[...,:2];coord[...,5]=hi
    corners=np.empty((2*nx,2*ny,2*nz))
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):corners[a::2,b::2,c::2]=z[a:a+nx,b:b+ny,c:c+nz]
    return coord.ravel(),corners.ravel(order="F")


def grid_arrays(g,o):
    m,grid=reservoir_geometry(g,shape=SHAPE)
    nx,ny,nz=SHAPE
    x=(np.arange(nx)+.5)/nx;y=(np.arange(ny)+.5)/ny
    X,Y=np.meshgrid(x,y,indexing="ij")
    centre=.5+o["channel_meander"]*np.sin(2*np.pi*X)
    channel=np.exp(-((Y-centre)/o["channel_width_fraction"])**2)
    layer=np.array([1.,2.1,.10,1.5,.65])
    k=o["base_permx_md"]*(.6+o["channel_contrast"]*channel[...,None])*layer
    lateral=np.array([.9,1.,.75,1.1,.85]);poro=np.broadcast_to((.12+.12*channel[...,None])*lateral,SHAPE).copy()
    return m,grid,k,poro


def make_deck(g,o):
    from pinneapple_simulation.oilfield import (OpmCartesianGrid,OpmDeadOilFluid,OpmReservoirCase,OpmWell,OpmControl,OpmScheduleInterval)
    from pinneapple_simulation.oilfield.opm_cases import reservoir_deck,_array_keyword
    m,grid,k,poro=grid_arrays(g,o)
    nx,ny,nz=SHAPE
    placeholder=OpmCartesianGrid((g["length_m"]/nx,)*nx,(g["width_m"]/ny,)*ny,(g["thickness_m"]/nz,)*nz,top_depth_m=TOP)
    wells=(OpmWell("WI1","injector",tuple((1,1,z) for z in (1,2,3))),
           OpmWell("WI2","injector",tuple((1,6,z) for z in (1,2,3))),
           OpmWell("WP1","producer",tuple((10,2,z) for z in (0,1,3,4))),
           OpmWell("WP2","producer",tuple((10,5,z) for z in (0,1,3,4))))
    schedule=tuple(OpmScheduleInterval(day,{"WI1":OpmControl("RATE",o["injection_m3_day"]*f,350.),
                                           "WI2":OpmControl("RATE",o["injection_m3_day"]*f,350.),
                                           "WP1":OpmControl("BHP",o["producer_bhp_bar"]),
                                           "WP2":OpmControl("BHP",o["producer_bhp_bar"])}) for day,f in zip(DAYS,(.6,1.,.9),strict=True))
    depth=m.nodes[m.cells].mean(1)[:,2].reshape(SHAPE,order="F")
    p=220.+800.*9.80665*depth/1e5
    cfg=OpmReservoirCase(grid=placeholder,fluid=OpmDeadOilFluid(),porosity=poro,
                       permx_md=k,permy_md=.7*k,permz_md=.07*k,initial_pressure_bar=p,
                       initial_water=.2,wells=wells,schedule=schedule)
    deck=reservoir_deck(cfg)
    start=deck.index("GRID\n")+len("GRID\n");end=deck.index("PORO\n",start)
    coord,zcorn=eclipse_geometry(grid)
    deck=deck[:start]+_array_keyword("COORD",coord)+_array_keyword("ZCORN",zcorn)+"ACTNUM\n "+str(np.prod(SHAPE))+"*1 /\n"+deck[end:]
    deck=deck.replace("PINNEAPPLE CONFIGURABLE CARTESIAN OIL WATER","PINNEAPPLE SYNTHETIC CORNER POINT WATERFLOOD")
    return deck,m,grid,cfg,coord,zcorn


def _native_grid(path,coord,zcorn,grid):
    from pinneapple_simulation.oilfield.opm_cases import _summary_keywords
    arrays={}
    for k,typ,v in _summary_keywords(path,{"COORD","ZCORN","ACTNUM"}):
        if k in arrays:raise ValueError("duplicate native EGRID geometry keyword")
        arrays[k]=v
    n=int(np.prod(SHAPE))
    if set(arrays)!={"COORD","ZCORN","ACTNUM"} or len(arrays["ACTNUM"])!=n or not np.all(arrays["ACTNUM"]==1):
        raise ValueError("native EGRID not fully active or missing required geometry")
    if not np.allclose(arrays["COORD"],coord,rtol=0,atol=3e-4) or not np.allclose(arrays["ZCORN"],zcorn,rtol=0,atol=3e-4):
        raise ValueError("native EGRID geometry differs from generated geological mesh")
    native_z=np.asarray(arrays["ZCORN"],dtype=float).reshape(tuple(2*n for n in SHAPE),order="F")
    native_coord=np.asarray(arrays["COORD"],dtype=float).reshape(SHAPE[1]+1,SHAPE[0]+1,6)
    native=grid.copy();nx,ny,nz=SHAPE;seen=np.zeros(grid.shape[:-1],dtype=bool)
    native[...,:2]=np.broadcast_to(native_coord[...,:2].transpose(1,0,2)[:,:,None,:],grid[...,:2].shape)
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):
                sl=(slice(a,a+nx),slice(b,b+ny),slice(c,c+nz));z=native_z[a::2,b::2,c::2]-TOP
                prior=seen[sl]
                if not np.allclose(native[sl][...,2][prior],z[prior],rtol=0,atol=3e-4):raise ValueError("native EGRID shared corner discontinuity")
                native[sl][...,2]=z;seen[sl]=True
    if not seen.all():raise ValueError("incomplete native geometry")
    return native


def simulate_native(g,o,folder):
    from pinneapple_simulation.oilfield import OpmNumerics,run_opm_deck,read_opm_summary
    from pinneapple_simulation.oilfield.opm import _restart_keywords,_validate_report_times
    from pinneapple_simulation.oilfield.opm_cases import _validate_summary_time_coverage
    deck,generated,grid,cfg,coord,zcorn=make_deck(g,o)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    flow=run_opm_deck(deck,folder/"flow",trusted=True,executable=os.environ.get("OPM_FLOW_EXECUTABLE","flow"),
                      timeout_s=180.,threads=1,numerics=OpmNumerics(linear_solver="cprw"))
    native_grid=_native_grid(flow.workdir/"RESERVOIR.EGRID",coord,zcorn,grid)
    mesh=validate_hex(native_grid.reshape(-1,3),generated.cells)
    query=mesh.nodes[mesh.cells].mean(axis=1)
    frames=[]
    for key,a in _restart_keywords(flow.restart,gas=False):
        if key=="SEQNUM":frames.append({})
        if not frames or key in frames[-1]:raise ValueError("invalid native restart sequence")
        frames[-1][key]=a
    n=len(mesh.cells);press=[];sw=[];days=[];steps=[]
    for f in frames:
        if set(f)!={"SEQNUM","INTEHEAD","DOUBHEAD","PRESSURE","SWAT"}:raise ValueError("missing native fields")
        h=f["INTEHEAD"];p=f["PRESSURE"];s=f["SWAT"]
        if tuple(h[8:11])!=SHAPE or h[11]!=n or h[2]!=1 or h[14]!=3 or len(p)!=n or len(s)!=n or not np.isfinite(p).all() or not np.isfinite(s).all() or np.any(p<=0) or np.any((s<0)|(s>1)):
            raise ValueError("native restart not matching fully-active corner-point SI field contract")
        press.append(p.astype(float)*1e5);sw.append(s.astype(float));days.append(float(f["DOUBHEAD"][0]));steps.append(int(f["SEQNUM"][0]))
    time=_validate_report_times(days,DAYS,steps)
    summary=read_opm_summary(flow);_validate_summary_time_coverage(summary.time_s/86400.,np.asarray(days))
    target=np.column_stack((press[-1],sw[-1]))
    mesh.export(folder)
    np.savez_compressed(folder/"native_fields.npz",query_m=query,target=target,time_s=time,pressure_pa=press,water_saturation=sw,
                        permx_md=cfg.permx_md,porosity=cfg.porosity,summary_values=summary.values,summary_time_s=summary.time_s)
    # Record exact deck completion mapping to each native active cell, i-fastest.
    completions={w.name:[{"ijk_zero_based":list(ijk),"native_cell_index":int(np.ravel_multi_index(ijk,SHAPE,order="F"))}
                         for ijk in w.completions] for w in cfg.wells}
    provenance={"solver":"OPM Flow","version":flow.version,"source_hashes":dict(flow.hashes),"geometry":"native EGRID COORD/ZCORN/ACTNUM verified against generated deck; fully active 12x8x5 corner-point",
                "geometry_parameters":g,"operating_parameters":o,"reference_origin_m":TOP,"query_source":"actual native cell corners averaged in Eclipse i-fastest order; no field interpolation",
                "n_cells":n,"n_surface_triangles":len(mesh.surface_triangles),"volume_m3":float(mesh.volumes.sum()),"native_final_time_s":float(time[-1]),
                "well_deck_completions":completions,"units":{"pressure_pa":"Pa (METRIC restart bar times 100000)","water_saturation":"1","query_m":"m relative to 1700m depth datum"},
                "limitations":"Synthetic undulating five-layer curved geological domain, four wells, dead oil/water. Not history matched, no fault offsets/inactive cells, experimental or production approval."}
    (folder/"provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    return mesh,query,target


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name!=CASE_NAME:raise ValueError(case_name)
    problem=pp.lpm.problem(CASE_NAME,dim=3,title="Synthetic dipping corner-point waterflood with four wells",domain="petroleum reservoir engineering",
        fields={"pressure_pa":"Pa","water_saturation":"1"},field_scale=(2e7,1.),characteristic_length_m=600.,
        geometry_params={"length_m":(500.,700.),"width_m":(380.,520.),"thickness_m":(35.,50.),"dip_m":(15.,30.),"dome_relief_m":(8.,20.)},
        operating_params={"base_permx_md":(70.,140.),"channel_contrast":(1.5,3.5),"channel_width_fraction":(.1,.2),"channel_meander":(.1,.2),"injection_m3_day":(100.,180.),"producer_bhp_bar":(195.,210.)},
        tolerance=.08,reference={"name":"OPM Flow native corner-point","implements":"solver","provenance":"Explicit COORD/ZCORN and native EGRID verified; native restart fields only","licence":"GPL-3.0-or-later"})
    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):raise ValueError("unsafe native label")
        mesh,q,t=simulate_native(spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=mesh.points,normals=mesh.normals,query=q,target=t)
    return problem,simulate
