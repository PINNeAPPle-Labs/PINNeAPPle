"""Refined physically longer double-pipe countercurrent CHT, actual OpenFOAM region meshes.

No shell-and-tube manifold claim. Native generated blockMesh, split regions,
mesh checks and final solved fields are retained in the case directory.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re

import numpy as np

CASE_NAME="exchanger_double_pipe_refined"
AXIAL=32
QUADRANT=8
RADIAL=(4,3,4)
END_TIME=40.
DELTA_T=.25


def _stream(flow,temperature):
    return dict(mass_flow=flow,density=998.,viscosity=.001,cp=4180.,thermal_k=.6,temperature_k=temperature)


def plan(g,o):
    from pinneapple_systems.process_components.cht_case_spec import plan_concentric_cht
    ri=g["inner_radius_m"];ro=ri+g["wall_thickness_m"];rs=ro+g["cold_gap_m"]
    cfg=plan_concentric_cht((ri,ro,rs),g["length_m"],_stream(o["hot_mass_kg_s"],o["hot_inlet_k"]),
             _stream(o["cold_mass_kg_s"],o["cold_inlet_k"]),o["wall_conductivity_w_m_k"],axial_cells=AXIAL,sectors=4*QUADRANT)
    if max(r["reynolds"] for r in cfg["regions"] if r["kind"]=="fluid")>500:raise ValueError("outside declared laminar regime")
    return cfg


def generate_inputs(g,o):
    from pinneapple_systems.process_components.cht_case import assemble_case
    cfg=plan(g,o)
    candidate=assemble_case(cfg,end_time=END_TIME,delta_t=DELTA_T,quadrant_cells=QUADRANT,radial_cells=RADIAL)
    if candidate["cell_count"]>20000:raise ValueError("native mesh budget exceeded")
    files=dict(candidate["files"])
    files["system/controlDict"]=files["system/controlDict"].replace("purgeWrite 2;","purgeWrite 0;").replace("writeFormat ascii;","writeFormat ascii;\nwritePrecision 15;")
    return cfg,files,candidate["cell_count"]


def _export_native_geometry(work,regions,folder):
    from pinneapple_simulation.external_solvers.openfoam.multi_region import _RegionMesh,_hash_mesh
    vertices=[];quads=[];points=[];normals=[];groups=[];owners=[];offset=0;cell_offset=0
    for name in ("hot","wall","cold"):
        region=regions.regions[name];path=work/"constant"/name/"polyMesh"
        if _hash_mesh(path)!=regions.provenance["mesh_sha256"][name]:raise ValueError("native CHT mesh checksum mismatch")
        mesh=_RegionMesh(path,len(region.cell_centres))
        if not np.array_equal(mesh.centres,region.cell_centres):raise ValueError("native mesh cell-centre order differs from fields")
        vertices.append(mesh.points)
        for patch,(start,n) in mesh.ranges.items():
            # Keep one copy of each fluid/wall interface (solid side); other
            # patch faces are actual exterior/caps of the computational domain.
            if name!="wall" and mesh.patches[patch].get("type")=="mappedWall":continue
            for i in range(start,start+n):
                ids=mesh.indices[mesh.offsets[i]:mesh.offsets[i+1]]
                if len(ids)!=4:raise ValueError("refined native blockMesh must retain quadrilateral boundary faces")
                xyz=mesh.points[ids];centre=xyz.mean(0)
                normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])+np.cross(xyz[2]-xyz[0],xyz[3]-xyz[0])
                size=np.linalg.norm(normal)
                if size<=0:raise ValueError("degenerate native patch face")
                normal/=size;owner=int(mesh.owner[i])
                if normal@(centre-mesh.centres[owner])<0:
                    ids=ids[::-1];normal=-normal
                quads.append(ids+offset);points.append(centre);normals.append(normal);groups.append(name+":"+patch);owners.append(cell_offset+owner)
        offset+=len(mesh.points);cell_offset+=len(mesh.centres)
    xyz=np.vstack(vertices);faces=np.asarray(quads,dtype=int);tri=faces[:,[0,1,2,0,2,3]].reshape(-1,3)
    points=np.asarray(points);normals=np.asarray(normals)
    np.savez_compressed(folder/"geometry.npz",vertices_m=xyz,surface_quad_faces=faces,surface_triangles=tri,
                        surface_owner=np.asarray(owners),points_m=points,normals=normals,surface_group=np.asarray(groups))
    with (folder/"surface.obj").open("w",encoding="ascii") as f:
        f.write("# Actual OpenFOAM regional boundary faces, metres, shared interfaces once\n")
        for p in xyz:f.write("v "+" ".join(format(v,".16g") for v in p)+"\n")
        for i,row in enumerate(faces):
            f.write("g "+groups[i].replace(":","_")+"\n")
            for ids in (row[:3],row[[0,2,3]]):f.write("f "+" ".join(str(j+1) for j in ids)+"\n")
    return points,normals,len(tri)


def simulate_native(g,o,folder):
    from pinneapple_simulation.external_solvers.openfoam.native_case import _stage_inputs,NativeField
    from pinneapple_simulation.external_solvers.openfoam.multi_region import _run_multi,MultiRegionCHTConfig,RegionRequest
    from pinneapple_simulation.external_solvers.openfoam.concentric_cht import _stream_request,_diagnostics,_T
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    cfg,files,n_cells=generate_inputs(g,o)
    source=folder/"source";work=folder/"native"
    source.mkdir();work.mkdir()
    for name,text in files.items():
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
    manifest=_stage_inputs(source,work)
    request=MultiRegionCHTConfig((_stream_request("hot"),_stream_request("cold"),RegionRequest("wall","solid",(NativeField("T",1,_T),))),
                                 END_TIME,sample_times="all",timeout_s=240,max_cells=20000)
    result=_run_multi(work,request,manifest)
    if not result.completed or not np.isclose(result.times[-1],END_TIME,rtol=0,atol=1e-8):raise RuntimeError("incomplete native CHT")
    points,normals,n_tri=_export_native_geometry(work,result,folder)
    query=[];target=[];labels=[];fields={"time_s":result.times}
    for name in ("hot","wall","cold"):
        r=result.regions[name]
        query.append(r.cell_centres);target.append(r.fields["T"][-1]);labels.extend([name]*len(r.cell_centres))
        fields[name+"_cell_centres_m"]=r.cell_centres;fields[name+"_cell_volumes_m3"]=r.cell_volumes
        for field,value in r.fields.items():fields[name+"_"+field]=value
    q=np.vstack(query);t=np.vstack(target)
    if len(q)!=n_cells or t.shape!=(len(q),1) or not np.isfinite(t).all() or t.min()<o["cold_inlet_k"]-1 or t.max()>o["hot_inlet_k"]+1:
        raise RuntimeError("native CHT cell count/temperature envelope invalid")
    np.savez_compressed(folder/"native_fields.npz",**fields,lpm_query_m=q,lpm_temperature_k=t,lpm_query_region=np.asarray(labels))
    for name,log in result.logs.items():(folder/(name+".log")).write_text(log)
    report={"solver":"OpenFOAM chtMultiRegionFoam","source":result.provenance,"geometry":cfg["geometry"],"mesh_cells":n_cells,"surface_triangles":n_tri,
            "generated_input_hashes":manifest,"diagnostics":_diagnostics(result,cfg,8000.,500.),"native_final_time_s":float(result.times[-1]),
            "limits":"Refined straight countercurrent double-pipe physical geometry, single-phase low-Re constant properties; no shell-and-tube headers/manifold or calibrated industrial heat exchanger."}
    (folder/"provenance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return points,normals,q,t


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name!=CASE_NAME:raise ValueError(case_name)
    problem=pp.lpm.problem(CASE_NAME,dim=3,title="Refined straight industrial double-pipe CHT",domain="industrial thermal equipment",
        fields={"temperature_k":"K"},field_scale=(100.,),characteristic_length_m=.55,tolerance=.05,
        geometry_params={"inner_radius_m":(.018,.025),"wall_thickness_m":(.002,.004),"cold_gap_m":(.012,.02),"length_m":(.45,.65)},
        operating_params={"hot_mass_kg_s":(.008,.012),"cold_mass_kg_s":(.01,.016),"hot_inlet_k":(318.,333.),"cold_inlet_k":(288.,300.),"wall_conductivity_w_m_k":(12.,20.)},
        reference={"name":"OpenFOAM refined native CHT double pipe","implements":"solver","provenance":"Native checked multi-region cell fields, actual polyMesh and source hashes","licence":"Apache-2.0"})
    def simulate(spec):
        problem.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):raise ValueError("unsafe native label")
        p,n,q,t=simulate_native(spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=p,normals=n,query=q,target=t)
    return problem,simulate
