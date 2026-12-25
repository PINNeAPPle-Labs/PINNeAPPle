"""Profiled civil automotive impact and material characterization native CCX cases.

Actual nonprismatic meshes. The crash-box reference remains guided low-speed
elastic impact against a fixed barrier (no folding or crashworthiness claim).
The profiled coupon uses quasi-static elastoplastic compression and free
unloading rather than incorrectly applying a uniform-bar analytical screen.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from .industrial_geometry import HEX_FACES, tapered_crash_box, profiled_material_coupon, validate_hex

CASE_NAMES=("automotive_crash_box","elastoplastic_profiled_coupon")


def _nodes(mesh,offset=0):
    return [f"{i+offset+1}, "+", ".join(format(0. if abs(v)<1e-14 else v,".12g") for v in p) for i,p in enumerate(mesh.nodes)]


def _cells(mesh,node_offset=0,element_offset=0):
    return [f"{i+element_offset+1}, "+", ".join(str(j+node_offset+1) for j in row) for i,row in enumerate(mesh.cells)]


def _set(ids):
    return [", ".join(str(i) for i in ids[k:k+16]) for k in range(0,len(ids),16)]


def _planar_faces(mesh,x,element_offset=0):
    from pinneapple_simulation.external_solvers.calculix.contact.mesh import FACES
    faces=[]
    for i,row in enumerate(mesh.cells):
        for number,local in FACES.items():
            if np.allclose(mesh.nodes[row[list(local)],0],x,rtol=0,atol=1e-10):
                faces.append(f"{i+element_offset+1}, S{number}")
    if not faces:raise ValueError("missing actual contact face")
    return faces


def _barrier(g,gap):
    x=g["length_m"]+gap;W=g["width_m"];H=g["depth_m"]
    grid=np.stack(np.meshgrid([x,x+.015],[-W,0.,W],[-H,0.,H],indexing="ij"),axis=-1)
    ids=np.arange(grid.size//3).reshape(grid.shape[:-1]);cells=[]
    for j in range(2):
        for k in range(2):cells.append([ids[0,j,k],ids[1,j,k],ids[1,j+1,k],ids[0,j+1,k],ids[0,j,k+1],ids[1,j,k+1],ids[1,j+1,k+1],ids[0,j+1,k+1]])
    return validate_hex(grid.reshape(-1,3),cells)


def _lumped_mass(mesh,density):
    """Consistent shape-function volume quadrature then row-sum lumping."""
    uvw=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    weights=np.zeros(len(mesh.nodes));cell_xyz=mesh.nodes[mesh.cells]
    for a in (-1/np.sqrt(3),1/np.sqrt(3)):
        for b in (-1/np.sqrt(3),1/np.sqrt(3)):
            for c in (-1/np.sqrt(3),1/np.sqrt(3)):
                q=np.array([a,b,c]);fac=1+uvw*q
                N=np.prod(fac,axis=1)/8
                grad=np.column_stack([uvw[:,k]*np.prod(fac[:,[j for j in range(3) if j!=k]],axis=1)/8 for k in range(3)])
                det=np.linalg.det(cell_xyz.transpose(0,2,1)@grad)
                if np.any(det<=0):raise ValueError("invalid native geometry Jacobian")
                np.add.at(weights,mesh.cells.ravel(),(det[:,None]*N[None,:]*density).ravel())
    return weights


def crash_deck(g,o):
    moving=tapered_crash_box(g);gap=.0005;wall=_barrier(g,gap)
    n=len(moving.nodes);e=len(moving.cells);ids=np.arange(1,n+1);wid=np.arange(n+1,n+len(wall.nodes)+1)
    L=g["length_m"];c=np.sqrt(o["young_modulus_pa"]/o["density_kg_m3"])
    end=gap/o["speed_m_s"]+.75*L/c
    edges=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
    x=moving.nodes[moving.cells]
    h=min(float(np.linalg.norm(x[:,a]-x[:,b],axis=1).min()) for a,b in edges)
    dt=.06*h/c
    if end/dt>20000 or o["speed_m_s"]>5 or o["speed_m_s"]/c>.04:raise ValueError("outside bounded guided low-speed elastic impact")
    freq=max(1,int(end/dt/100));inc=int(np.ceil(end/dt))+1000
    lines=["*HEADING","Civil automotive guided tapered hollow crash-box elastic impact","*NODE",*_nodes(moving),*_nodes(wall,n),
           "*ELEMENT, TYPE=C3D8, ELSET=MOVINGEL",*_cells(moving),"*ELEMENT, TYPE=C3D8, ELSET=WALLEL",*_cells(wall,n,e),
           "*NSET, NSET=MOVING",*_set(ids),"*NSET, NSET=WALLFIX",*_set(wid),
           "*MATERIAL, NAME=MAT","*ELASTIC",f"{o['young_modulus_pa']:.12g}, 0","*DENSITY",f"{o['density_kg_m3']:.12g}",
           "*SOLID SECTION, ELSET=MOVINGEL, MATERIAL=MAT","*SOLID SECTION, ELSET=WALLEL, MATERIAL=MAT",
           "*SURFACE, NAME=MASTER, TYPE=ELEMENT",*_planar_faces(wall,L+gap,e),
           "*SURFACE, NAME=SLAVE, TYPE=ELEMENT",*_planar_faces(moving,L),
           "*SURFACE INTERACTION, NAME=CONTACTLAW","*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",f"{o['young_modulus_pa']/h:.12g}",
           "*CONTACT PAIR, INTERACTION=CONTACTLAW, TYPE=SURFACE TO SURFACE","SLAVE, MASTER",
           "*BOUNDARY","WALLFIX, 1, 3, 0","MOVING, 2, 3, 0",
           "*INITIAL CONDITIONS, TYPE=VELOCITY",f"MOVING, 1, {o['speed_m_s']:.12g}",
           f"*STEP, NLGEOM, INC={inc}","*DYNAMIC, EXPLICIT=2, ALPHA=-0.05",f"{dt:.12g}, {end:.12g}, {dt*1e-6:.12g}, {dt:.12g}",
           f"*NODE FILE, FREQUENCY={freq}","U, V, RF",f"*EL FILE, FREQUENCY={freq}","S",
           f"*EL PRINT, ELSET=MOVINGEL, TOTALS=ONLY, FREQUENCY={freq}","ELKE, ELSE",
           f"*NODE PRINT, NSET=WALLFIX, TOTALS=ONLY, FREQUENCY={freq}","RF",
           f"*CONTACT FILE, FREQUENCY={freq}","CDISP, CSTRESS","*END STEP"]
    return "\n".join(lines)+"\n",moving,wall,end,gap


def coupon_deck(g,o, *, axial_refinement=1, cross_refinement=1, increment=.05, uniform_control=False):
    if not 0<increment<=.05:
        raise ValueError("invalid coupon step increment")
    mesh=profiled_material_coupon(g,axial_refinement=axial_refinement,cross_refinement=cross_refinement,uniform_control=uniform_control)
    L=g["length_m"]
    ids=np.arange(1,len(mesh.nodes)+1)
    root=ids[np.isclose(mesh.nodes[:,0],0)];tip=ids[np.isclose(mesh.nodes[:,0],L)]
    p=mesh.nodes[root-1];corner=root[np.argmin(p[:,1]+p[:,2])];edge=root[np.argmax(p[:,1]-p[:,2])]
    supports=["ROOT, 1, 1, 0",f"{corner}, 2, 3, 0",f"{edge}, 3, 3, 0"]
    displacement=-L*o["peak_compression"]
    lines=["*HEADING","Civil profiled material coupon quasistatic elastoplastic compression and free unloading","*NODE",*_nodes(mesh),
           "*ELEMENT, TYPE=C3D8, ELSET=COUPON",*_cells(mesh),"*NSET, NSET=ROOT",*_set(root),"*NSET, NSET=TIP",*_set(tip),
           "*MATERIAL, NAME=MAT","*ELASTIC",f"{o['young_modulus_pa']:.12g}, {o['poisson_ratio']:.12g}",
           "*PLASTIC, HARDENING=ISOTROPIC",f"{o['yield_stress_pa']:.12g}, 0",f"{o['yield_stress_pa']+.1*o['hardening_modulus_pa']:.12g}, .1",
           "*SOLID SECTION, ELSET=COUPON, MATERIAL=MAT","*BOUNDARY",*supports,
           "*STEP, NLGEOM, INC=1000","*STATIC",".025, 1., 1e-8, .05","*BOUNDARY",f"TIP, 1, 1, {displacement:.12g}",
           "*NODE FILE, FREQUENCY=1","U, RF","*EL FILE, FREQUENCY=1","S, PE, E","*END STEP",
           "*STEP, NLGEOM, INC=1000","*STATIC",".025, 1., 1e-8, .05","*BOUNDARY, OP=NEW",*supports,
           "*NODE FILE, FREQUENCY=1","U, RF","*EL FILE, FREQUENCY=1","S, PE, E","*END STEP"]
    deck="\n".join(lines)+"\n"
    if increment != .05:
        deck=deck.replace(".025, 1., 1e-8, .05",f"{increment/2:.12g}, 1., 1e-8, {increment:.12g}")
    return deck,mesh,tip,displacement


def coupon_replay_with_ramped_reaction(deck,tip,reaction):
    """Release imposed displacements with the measured peak reaction, then ramp to zero.

    This is a numerically continuous quasi-static free-unloading path, not a
    prescribed final residual displacement. First-step compression is replayed
    on the identical mesh and material. All nodal applied forces are zero at
    the end; the native final displacement and plastic strain remain outputs.
    """
    reaction=np.asarray(reaction,dtype=float)
    if reaction.shape!=(len(tip),) or not np.isfinite(reaction).all() or reaction.sum()>=0:
        raise ValueError("expected finite net compressive native tip reaction")
    if deck.count("*END STEP\n")!=2 or "*BOUNDARY, OP=NEW" not in deck:
        raise ValueError("expected two-step loading/free-unloading deck")
    deck=deck.replace("*STEP, NLGEOM, INC=1000","*AMPLITUDE, NAME=UNLOADING\n0., 1., 1., 0.\n*STEP, NLGEOM, INC=1000",1)
    a,b=deck.rsplit("*NODE FILE, FREQUENCY=1",1)
    line="\n".join(f"{int(n)}, 1, {f:.12g}" for n,f in zip(tip,reaction,strict=True))
    return a+"*CLOAD, AMPLITUDE=UNLOADING\n"+line+"\n*NODE FILE, FREQUENCY=1"+b


def read_coupon_integration_peeq(text,n_elements,times):
    """Read actual PEEQ from every C3D8 integration point in the native DAT."""
    header=re.compile(r"equivalent plastic strain .*for set COUPON and time\s+([+\-0-9.Ee]+)")
    frames=[];when=[];values=None;seen=None
    def finish():
        if values is not None:
            if not seen.all() or not np.isfinite(values).all() or np.any(values<0):
                raise ValueError("incomplete or nonphysical native integration-point PEEQ")
            frames.append(values.copy())
    for line in text.splitlines():
        match=header.search(line)
        if match:
            finish();when.append(float(match.group(1)))
            values=np.empty((n_elements,8));seen=np.zeros_like(values,dtype=bool)
            continue
        if values is None or not line.strip():continue
        fields=line.split()
        if len(fields)!=3:raise ValueError("unexpected native PEEQ record")
        e,q=int(fields[0])-1,int(fields[1])-1
        if not (0<=e<n_elements and 0<=q<8) or seen[e,q]:
            raise ValueError("duplicate or invalid native integration-point record")
        values[e,q]=float(fields[2]);seen[e,q]=True
    finish()
    a=np.asarray(frames)
    if a.shape!=(len(times),n_elements,8) or not np.allclose(when,times,rtol=6e-6,atol=1e-10):
        raise ValueError("native integration-point PEEQ not aligned to nodal histories")
    if np.any(np.diff(a,axis=0)<-1e-8):
        raise ValueError("equivalent plastic strain decreased at native integration points")
    return a


def _matched(native,mesh,wall=None):
    expected=mesh.nodes if wall is None else np.vstack((mesh.nodes,wall.nodes))
    ids=native.frd.node_ids
    if set(ids.tolist())!=set(range(1,len(expected)+1)) or not np.allclose(native.frd.coordinates,expected[ids-1],rtol=8e-6,atol=1e-8):
        raise ValueError("native geometry node order/coordinate mismatch")
    cells=mesh.cells+1 if wall is None else np.vstack((mesh.cells+1,wall.cells+len(mesh.nodes)+1))
    if {tuple(sorted(row)) for row in cells}!={tuple(sorted(e.node_ids)) for e in native.frd.elements}:raise ValueError("native FRD topology mismatch")
    lookup={int(v):i for i,v in enumerate(ids)}
    order=np.array([lookup[i] for i in range(1,len(mesh.nodes)+1)])
    return validate_hex(native.frd.coordinates[order],mesh.cells),order


def simulate_native(case,g,o,folder, *, coupon_options=None, integration_stress=False):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase,run_native_case
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    if case=="automotive_crash_box":
        from pinneapple_simulation.external_solvers.calculix.automotive_impact import read_impact_energy,_aligned_frames
        deck,generated,wall,end,gap=crash_deck(g,o)
        r=run_native_case(NativeCase(deck,"SI",required_fields=("DISP","VELO","STRESS","FORC","CONTACT")),folder/"ccx",timeout=180.)
        mesh,order=_matched(r,generated,wall);log=(r.workdir/"solver.log").read_text()
        if "Explicit time integration" not in log:raise ValueError("native explicit dynamics not confirmed")
        energy=read_impact_energy(log);time=energy.time
        if not np.isclose(time[-1],end,rtol=6e-6,atol=1e-12):raise ValueError("native impact incomplete")
        u=_aligned_frames(r,"DISP",time);v=_aligned_frames(r,"VELO",time);s=_aligned_frames(r,"STRESS",time)
        contact=_aligned_frames(r,"CONTACT",time);forces=_aligned_frames(r,"FORC",time)
        if r.field("VELO").components!=("V1","V2","V3") or "SXX" not in r.field("STRESS").components or "CPRESS" not in r.field("CONTACT").components:raise ValueError("native field components mismatch")
        ids=r.frd.node_ids;front=order[np.isclose(mesh.nodes[:,0],g["length_m"],rtol=0,atol=1e-8)]
        w=_lumped_mass(generated,o["density_kg_m3"]);mass=float(w.sum());e0=.5*mass*o["speed_m_s"]**2
        err=float(np.max(abs(energy.total-energy.work-e0))/e0)
        if not np.isfinite(err) or err>.05 or not np.allclose(energy.initial,e0,rtol=1e-3,atol=1e-12) or np.max(contact[:,front,r.field("CONTACT").components.index("CPRESS")])<=0:
            raise ValueError("native impact energy/contact screen failed")
        wall_ids=np.flatnonzero(ids>len(mesh.nodes));wall_force=forces[:,wall_ids,0].sum(1)
        t=np.r_[0,time];f=np.r_[0,wall_force];impulse=float(np.sum(np.diff(t)*.5*(f[:-1]+f[1:])))
        momentum_err=abs(impulse-(v[-1,order,0]@w-mass*o["speed_m_s"]))/(mass*o["speed_m_s"])
        if not np.isfinite(momentum_err) or momentum_err>.05:raise ValueError("native impact momentum screen failed")
        target=np.column_stack((u[-1,order,0],v[-1,order,0],s[-1,order,r.field("STRESS").components.index("SXX")],.5*o["density_kg_m3"]*np.sum(v[-1,order]**2,axis=1)))
        wall.export(folder/"barrier_geometry")
        np.savez_compressed(folder/"native_fields.npz",time_s=time,query_m=mesh.nodes,target=target,displacement_m=u,velocity_m_s=v,stress_pa=s,
                            contact=contact,force_n=forces,native_node_ids=ids,total_energy_j=energy.total,work_j=energy.work)
        evidence={"native_final_time_s":float(time[-1]),"energy_residual_relative":err,"momentum_residual_relative":float(momentum_err),"mass_kg":mass,
                  "scope":"Guided elastic low-speed axial contact of actual tapered hollow crash-box; lateral constrained, not folding/crush plasticity, complete vehicle or crash safety."}
    elif case=="elastoplastic_profiled_coupon":
        if coupon_options is None:
            coupon_options={}
        deck,generated,tip,displacement=coupon_deck(g,o,**coupon_options)
        # Abrupt displacement release can give a nonconvergent load jump.
        # Solve the exact compression first and apply measured nodal reactions
        # as equivalent loads at the start of step two, ramped down to zero.
        preload_deck=deck.split("*END STEP\n",1)[0]+"*END STEP\n"
        preload=run_native_case(NativeCase(preload_deck,"SI",required_fields=("DISP","FORC","PE")),folder/"ccx_preload",timeout=180.)
        _matched(preload,generated)
        before=preload.field("DISP").aligned(tip)[:,0]
        reaction=preload.field("FORC").aligned(tip)[:,0]
        if not np.allclose(before,displacement,rtol=2e-4,atol=1e-9):raise ValueError("native preload displacement mismatch")
        deck=coupon_replay_with_ramped_reaction(deck,tip,reaction)
        deck=deck.replace("*END STEP","*EL PRINT, ELSET=COUPON, FREQUENCY=1\n"+("S, PEEQ" if integration_stress else "PEEQ")+"\n*END STEP")
        r=run_native_case(NativeCase(deck,"SI",required_fields=("DISP","STRESS","PE","FORC","TOSTRAIN")),folder/"ccx",timeout=180.)
        mesh,order=_matched(r,generated);log=(r.workdir/"solver.log").read_text()
        if log.count("Static analysis was selected")<2 or "Nonlinear material laws are taken into account" not in log:raise ValueError("native nonlinear static two-step analysis not confirmed")
        ids=r.frd.node_ids;tip_mask=np.isin(ids,tip)
        frames=[f for f in r.frd.fields if f.name=="DISP"];u=np.stack([f.aligned(ids) for f in frames]);times=np.array([f.abscissa for f in frames])
        if len(times)<2 or np.any(np.diff(times)<=0):raise ValueError("missing/nonmonotonic native load-unload output")
        fframes=[f for f in r.frd.fields if f.name=="FORC"];pt=[f for f in r.frd.fields if f.name=="PE"]
        if len(fframes)!=len(times) or len(pt)!=len(times) or not np.allclose([f.abscissa for f in fframes],times,rtol=6e-6,atol=1e-10) or not np.allclose([f.abscissa for f in pt],times,rtol=6e-6,atol=1e-10):
            raise ValueError("native material histories do not align")
        force=np.stack([f.aligned(ids) for f in fframes]);pe=np.stack([f.aligned(ids) for f in pt]);tip_u=u[:,tip_mask,0].mean(1);tip_force=force[:,tip_mask,0].sum(1)
        peak=int(np.argmin(tip_u));scale=float(np.max(np.abs(tip_force)))
        replay_idx=int(np.argmin(np.abs(times-1.)))
        replay_force=force[replay_idx,tip_mask,0]
        # Match by native IDs (not incidental FRD storage order).
        expected_replay=np.array([reaction[np.flatnonzero(tip==n)[0]] for n in ids[tip_mask]])
        if not np.isclose(times[replay_idx],1.,rtol=1e-6) or not np.allclose(replay_force,expected_replay,rtol=2e-4,atol=.02):
            raise ValueError("compression replay reaction before free unloading mismatch")
        # Native nodal extrapolation of integration-point PEEQ may overshoot
        # below zero at a yield front. Preserve it for diagnosis; supervise
        # on physical integration-point values, not clipped nodal negatives.
        dat_text=(r.workdir/"job.dat").read_text()
        extra={}
        if integration_stress:
            from .civil_profiled_plasticity import parse_integration_stress
            stress,peeq_text=parse_integration_stress(dat_text,len(mesh.cells),times)
            extra["native_integration_stress_pa"]=stress
            dat_text=peeq_text
        gp=read_coupon_integration_peeq(dat_text,len(mesh.cells),times)
        if peak>=len(times)-1 or not np.isclose(tip_u[peak],displacement,rtol=2e-4,atol=1e-9) or not displacement<tip_u[-1]<0 or scale<=0 or abs(tip_force[-1])/scale>.01 or np.max(gp[-1])<=0:
            raise ValueError("native profile coupon compression/free unload/plasticity screen failed")
        # Common cell-center query: exact C3D8 shape-function center value
        # for native displacements, and arithmetic integration-point mean PE
        # as an element-local positive summary (not volume-weighted mean).
        query=mesh.nodes[mesh.cells].mean(1)
        target=np.column_stack((u[-1,order,0][mesh.cells].mean(1),gp[-1].mean(1)))
        np.savez_compressed(folder/"native_fields.npz",time=times,query_m=query,target=target,displacement_m=u,
                            native_nodal_pe_extrapolated=pe,native_integration_peeq=gp,force_n=force,
                            native_node_ids=ids,tip_force_n=tip_force,tip_displacement_m=tip_u,**extra)
        evidence={"peak_displacement_m":float(tip_u[peak]),"residual_tip_displacement_m":float(tip_u[-1]),"final_force_relative_peak":float(abs(tip_force[-1])/scale),"preload_native_manifest":preload.manifest,
                  "unloading":"Measured native peak nodal axial reactions restated as CLOAD and ramped to zero; native compression replay checked.",
                  "native_nodal_extrapolation_min":float(pe.min()),"native_integration_peeq_min":float(gp.min()),
                  "query_source":"C3D8 physical center displacement interpolated with center shape functions; final PEEQ arithmetic mean of eight native integration points. Not clipped nor nodal extrapolation.",
                  "scope":"Quasi-static compression and free unloading of profiled material coupon. Numerical residual, force and integration-point PEEQ screen only; not calibrated plastic work/energy closure, test standard, fracture or material qualification."}
    else:raise ValueError(case)
    if not np.isfinite(target).all():raise ValueError("invalid native targets")
    if case=="automotive_crash_box":query=mesh.nodes
    mesh.export(folder)
    report={"solver":"CalculiX","version":r.manifest["solver_version"],"native_manifest":r.manifest,"geometry_parameters":g,"operating_parameters":o,
            "n_cells":len(mesh.cells),"n_surface_triangles":len(mesh.surface_triangles),**evidence,"production_approved":False}
    (folder/"provenance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return mesh,query,target


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name=="automotive_crash_box":
        g={"length_m":(.12,.18),"width_m":(.04,.05),"depth_m":(.035,.045),"wall_thickness_m":(.003,.004),"waist_ratio":(.75,.88)}
        o={"young_modulus_pa":(80e6,120e6),"density_kg_m3":(900.,1100.),"speed_m_s":(1.5,2.5)}
        fields={"ux":"m","vx":"m/s","sigma_xx":"Pa","kinetic_energy_density":"J/m^3"};scales=(.001,2.,1e6,2e3);L=.15
    elif case_name=="elastoplastic_profiled_coupon":
        g={"length_m":(.045,.055),"grip_width_m":(.009,.012),"depth_m":(.008,.011),"gauge_ratio":(.62,.78)}
        o={"young_modulus_pa":(1.8e9,2.2e9),"poisson_ratio":(.25,.32),"yield_stress_pa":(9e6,11e6),"hardening_modulus_pa":(80e6,120e6),"peak_compression":(.012,.016)}
        fields={"ux":"m","equivalent_plastic_strain":"1"};scales=(5e-4,.01);L=.05
    else:raise ValueError(case_name)
    problem=pp.lpm.problem(case_name,dim=3,title=case_name.replace("_"," "),domain="civil structural mechanics",fields=fields,field_scale=scales,
        characteristic_length_m=L,geometry_params=g,operating_params=o,tolerance=.2,reference={"name":"CalculiX native profiled volume","implements":"solver","provenance":"Actual native matched FRD coordinates, topology and fields; scoped admission checks","licence":"Apache-2.0"})
    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):raise ValueError("unsafe native label")
        mesh,q,t=simulate_native(case_name,spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=mesh.points,normals=mesh.normals,query=q,target=t)
    return problem,simulate
