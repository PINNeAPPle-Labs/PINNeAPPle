"""Native structural variants: upset drill tool joints and curved stiffened civil hull plating.

Explicit trusted CalculiX decks use the generated mesh and measured native
force-equilibrium screen. No entire well, vessel, fatigue or certification.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np

from .industrial_geometry import curved_stiffened_panel, drill_tool_joint, validate_hex

CASE_NAMES=("drill_tool_joint","civil_stiffened_hull_panel")


def _area(q):
    return .5*(np.linalg.norm(np.cross(q[1]-q[0],q[2]-q[0]))+np.linalg.norm(np.cross(q[2]-q[0],q[3]-q[0])))


def design(case,g,o):
    if case=="drill_tool_joint":
        mesh,tags=drill_tool_joint(g)
        load=np.zeros_like(mesh.nodes);support=np.zeros_like(mesh.nodes,dtype=bool)
        tip=mesh.surface_faces[tags=="top"];area=np.array([_area(mesh.nodes[f]) for f in tip]);total=area.sum()
        for face,A in zip(tip,area,strict=True):load[face,2]+=o["axial_force_n"]*A/(4*total)
        base=np.unique(mesh.surface_faces[tags=="bottom"]);support[base,2]=True
        a=base[np.argmax(mesh.nodes[base,0])];b=base[np.argmin(mesh.nodes[base,0])];support[a,:2]=True;support[b,1]=True
        scope="unthreaded tapered tool-joint drill pipe axial tension; no threads, rotation, torsion, contact or formation"
    elif case=="civil_stiffened_hull_panel":
        mesh,wet,perimeter=curved_stiffened_panel(g)
        load=np.zeros_like(mesh.nodes);support=np.zeros_like(mesh.nodes,dtype=bool);support[perimeter]=True
        for face,n,mid in zip(mesh.surface_faces[wet],mesh.normals[wet],mesh.points[wet],strict=True):
            p=1025.*9.80665*(o["top_submergence_m"]+g["height_m"]-mid[1]);load[face]-=p*_area(mesh.nodes[face])*n/4
        scope="curved civilian clamped hydrostatic plating bay with integrated thickened ribs, not complete hull or weld/detail qualification"
    else:raise ValueError(case)
    if not np.isfinite(load).all() or np.linalg.norm(load.sum(0))<=0:raise ValueError("invalid structural loads")
    lines=["*HEADING",scope,"*NODE"]
    lines.extend(f"{i+1}, "+", ".join(format(0. if abs(v)<1e-14 else v,".12g") for v in row) for i,row in enumerate(mesh.nodes))
    lines.append("*ELEMENT, TYPE=C3D8, ELSET=DOMAIN")
    lines.extend(f"{i+1}, "+", ".join(str(j+1) for j in row) for i,row in enumerate(mesh.cells))
    lines+= ["*MATERIAL, NAME=STEEL","*ELASTIC",f"{o['young_modulus_pa']:.12g}, {o['poisson_ratio']:.12g}","*SOLID SECTION, ELSET=DOMAIN, MATERIAL=STEEL","*BOUNDARY"]
    lines.extend(f"{i+1}, {j+1}, {j+1}, 0" for i,j in zip(*np.where(support),strict=True))
    lines+= ["*STEP","*STATIC","*CLOAD"]
    lines.extend(f"{i+1}, {j+1}, {load[i,j]:.12g}" for i,j in zip(*np.where(load!=0),strict=True))
    lines+= ["*NODE FILE","U, RF","*EL FILE","S","*END STEP"]
    return "\n".join(lines)+"\n",mesh,load,support,scope


def simulate_native(case,g,o,folder):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase,run_native_case
    deck,generated,loads,support,scope=design(case,g,o)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    result=run_native_case(NativeCase(deck,"SI",required_fields=("DISP","STRESS","FORC")),folder/"ccx",timeout=120.)
    ids=np.arange(1,len(generated.nodes)+1);actual=result.frd.node_ids
    if set(actual)!=set(ids):raise ValueError("native structural node set mismatch")
    lookup={int(v):i for i,v in enumerate(actual)};p=result.frd.coordinates[[lookup[i] for i in ids]]
    if not np.allclose(p,generated.nodes,rtol=8e-6,atol=1e-8):raise ValueError("native structural coordinates mismatch")
    if {tuple(sorted(e.node_ids)) for e in result.frd.elements}!={tuple(sorted(row+1)) for row in generated.cells}:
        raise ValueError("native FRD element connectivity mismatch")
    mesh=validate_hex(p,generated.cells)
    def data(name,components):
        f=result.field(name);return f.aligned(ids)[:,[f.components.index(c) for c in components]]
    u=data("DISP",("D1","D2","D3"));s=data("STRESS",("SXX","SYY","SZZ","SXY","SYZ","SZX"));f=data("FORC",("F1","F2","F3"))
    reaction=np.where(support,f-loads,0);balance=np.linalg.norm(loads.sum(0)+reaction.sum(0))/np.linalg.norm(loads.sum(0))
    if not np.isfinite(u).all() or not np.isfinite(s).all() or not np.isfinite(balance) or balance>2e-4:
        raise RuntimeError("native structural force-equilibrium failed")
    if case=="drill_tool_joint":target=np.column_stack((u,s[:,2]))
    else:
        a,b,c,d,e,f=s.T;vm=np.sqrt(np.maximum(0.,.5*((a-b)**2+(b-c)**2+(c-a)**2)+3*(d*d+e*e+f*f)))
        target=np.column_stack((u,vm))
        if np.max(np.linalg.norm(u,axis=1))/g["plate_thickness_m"]>.1:raise RuntimeError("small-deflection reference scope exceeded")
    mesh.export(folder)
    np.savez_compressed(folder/"native_fields.npz",query_m=p,target=target,displacement_m=u,stress_pa=s,applied_load_n=loads,reaction_n=reaction)
    info={"solver":"CalculiX","version":result.manifest["solver_version"],"scope":scope,"geometry_parameters":g,"operating_parameters":o,
          "native_manifest":result.manifest,"n_cells":len(mesh.cells),"n_surface_triangles":len(mesh.surface_triangles),"force_equilibrium_relative":float(balance),
          "max_displacement_m":float(np.max(np.linalg.norm(u,axis=1))),"query_source":"actual FRD coordinates and matched element IDs, native displacement/stress fields",
          "production_approved":False}
    (folder/"provenance.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    return mesh,p,target


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name not in CASE_NAMES:raise ValueError(case_name)
    if case_name=="drill_tool_joint":
        g={"length_m":(.45,.65),"inner_radius_m":(.035,.042),"outer_radius_m":(.055,.065),"upset_ratio":(1.2,1.45)}
        o={"young_modulus_pa":(195e9,215e9),"poisson_ratio":(.25,.32),"axial_force_n":(50e3,100e3)}
        fields={"ux":"m","uy":"m","uz":"m","sigma_zz":"Pa"};scales=(5e-6,5e-6,5e-5,3e7);L=.5
    else:
        g={"length_m":(1.1,1.5),"height_m":(.7,.95),"curvature_radius_m":(3.,5.),"plate_thickness_m":(.025,.035),"rib_height_m":(.04,.07)}
        o={"young_modulus_pa":(195e9,215e9),"poisson_ratio":(.26,.31),"top_submergence_m":(1.,3.)}
        fields={"ux":"m","uy":"m","uz":"m","von_mises":"Pa"};scales=(5e-5,5e-5,5e-4,5e7);L=1.3
    problem=pp.lpm.problem(case_name,dim=3,title=case_name.replace("_"," "),domain="civil industrial structural engineering",fields=fields,field_scale=scales,
        characteristic_length_m=L,geometry_params=g,operating_params=o,tolerance=.15,reference={"name":"CalculiX native C3D8 structure","implements":"solver","provenance":"Actual checked native mesh and FRD fields with independent force equilibrium","licence":"Apache-2.0"})
    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):raise ValueError("unsafe native label")
        mesh,q,t=simulate_native(case_name,spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=mesh.points,normals=mesh.normals,query=q,target=t)
    return problem,simulate
