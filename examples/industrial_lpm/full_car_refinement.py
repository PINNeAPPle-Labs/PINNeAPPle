"""Evidence audit for the existing civilian equivalent body early-contact reference.

No crashworthiness, human injury, ramming, weapon, or design optimization.
Separate one-direction mesh and temporal sensitivity at a fixed predeclared
ordinary civil illustration; no new operating/design selection.
"""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .industrial_geometry import validate_hex
from .advanced_mechanics import _lumped_mass

EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
def min_edge(mesh):
    xyz=mesh.nodes[mesh.cells]
    return min(float(np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1).min()) for a,b in EDGES)

def axial_subdivide(mesh,tags,factor):
    """Split only the axial parameter of existing mapped hexahedra, preserve physical geometry and region IDs."""
    if factor not in (1,2,3):
        raise ValueError("Unsupported prescribed axial refinement")
    if factor==1:return mesh,np.asarray(tags)
    nodes=list(mesh.nodes);edges={};cells=[];regions=[]
    # Old global nodes preserved with their IDs. Shared original edges create
    # one exact common child node per rational subdivision.
    def station(a,b,j):
        if j==0:return int(a)
        if j==factor:return int(b)
        if a>b:a,b,j=b,a,factor-j
        key=(int(a),int(b),j)
        if key not in edges:
            edges[key]=len(nodes);nodes.append((mesh.nodes[a]*(factor-j)+mesh.nodes[b]*j)/factor)
        return edges[key]
    for cell,tag in zip(mesh.cells,tags,strict=True):
        e=((cell[0],cell[1]),(cell[3],cell[2]),(cell[4],cell[5]),(cell[7],cell[6]))
        for j in range(factor):
            a=[station(*pair,j) for pair in e];b=[station(*pair,j+1) for pair in e]
            cells.append([a[0],b[0],b[1],a[1],a[2],b[2],b[3],a[3]])
            regions.append(tag)
    result=validate_hex(np.asarray(nodes),np.asarray(cells));return result,np.asarray(regions)

def sha(x):return hashlib.sha256(x).hexdigest()

def audit_fields(generated,operating,fields,geometry):
    """Recompute independent mass, impulse and final target from stored native frames."""
    p=geometry["vertices_m"];cells=geometry["hex_cells"]
    if not np.array_equal(cells,generated.cells) or not np.allclose(p,generated.nodes,rtol=8e-6,atol=1e-8):
        raise ValueError("Native geometry mismatch")
    if not np.array_equal(fields["query_m"],p):
        raise ValueError("Native target coordinates mismatch")
    time=fields["time_s"];ids=fields["native_node_ids"]
    if not np.isfinite(time).all() or len(time)<2 or time[0]<=0 or not np.all(np.diff(time)>0):
        raise ValueError("Nonmonotone native time")
    n=len(p);lookup={int(v):i for i,v in enumerate(ids)}
    if len(lookup)!=len(ids) or set(lookup)!=set(range(1,len(ids)+1)) or len(ids)<=n:
        raise ValueError("Native node identities mismatch")
    idx=np.array([lookup[i] for i in range(1,n+1)]);wall=np.flatnonzero(ids>n)
    weights=_lumped_mass(generated,operating["density_kg_m3"]);mass=float(weights.sum())
    v=fields["velocity_m_s"];u=fields["displacement_m"];s=fields["stress_pa"];force=fields["force_n"]
    for a in (v,u,s,force,fields["total_energy_j"],fields["work_j"]):
        if not np.isfinite(a).all() or len(a)!=len(time):raise ValueError("Incomplete native history")
    speed=operating["speed_m_s"];initial=np.array([mass*speed,0.,0.]);e0=.5*mass*speed**2
    momentum=np.einsum("tni,n->ti",v[:,idx],weights)
    wallforce=force[:,wall].sum(axis=1)
    impulse=np.cumsum(np.diff(np.r_[0.,time])[:,None]*.5*(np.vstack((np.zeros(3),wallforce[:-1]))+wallforce),axis=0)
    energy=fields["total_energy_j"]-fields["work_j"]
    # CCX writes native Cauchy Cartesian components in SXX,SYY,SZZ,SXY,SYZ,SZX order.
    ss=s[-1,idx];a,b,c,d,e,f=ss.T
    tensor=np.zeros((n,3,3));tensor[:,0,0]=a;tensor[:,1,1]=b;tensor[:,2,2]=c;tensor[:,0,1]=tensor[:,1,0]=d;tensor[:,1,2]=tensor[:,2,1]=e;tensor[:,2,0]=tensor[:,0,2]=f
    eig=np.linalg.eigvalsh(tensor);vm=np.sqrt(1.5*np.sum((eig-eig.mean(axis=1,keepdims=True))**2,axis=1))
    target=np.column_stack((u[-1,idx],v[-1,idx,0],vm))
    if not np.allclose(fields["target"],target,rtol=2e-6,atol=1e-8):raise ValueError("Native final target mismatch")
    kinetic=.5*np.einsum("tni,tni,n->t",v[:,idx],v[:,idx],weights)
    return {"nodes":n,"cells":len(cells),"mass_kg":mass,"time_samples":len(time),
        "energy_relative":float(np.max(abs(energy-e0))/e0),
        "momentum_final_relative":float(np.linalg.norm(impulse[-1]-(momentum[-1]-initial))/(mass*speed)),
        "momentum_history_relative":float(np.max(np.linalg.norm(impulse-(momentum-initial),axis=1))/(mass*speed)),
        "final_time_s":float(time[-1]),"initial_energy_j":float(e0),"final_kinetic_j":float(kinetic[-1]),
        "final_mass_weighted_axial_velocity_m_s":float(momentum[-1,0]/mass),
        "final_mass_weighted_axial_displacement_m":float(np.dot(u[-1,idx,0],weights)/mass),
        "final_mean_vm_pa":float(np.dot(vm,weights)/mass)}

def _read_npz(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as a:return {k:a[k] for k in a.files}

def audit_archives(native_zip,model_zip):
    """Authenticate six genuine archived native cases against the saved file/deck manifest."""
    from .full_car import impact_deck
    out={}
    with ZipFile(native_zip) as n,ZipFile(model_zip) as m:
        manifest=json.loads(m.read("native_manifest.json"))["cases"]
        dataset=json.loads(m.read("dataset/manifest.json"))
        records={d["label"]:d for d in dataset["designs"]}
        if set(records)!=set(manifest) or len(records)!=6:raise ValueError("Expected original six cases")
        for label,rec in manifest.items():
            prefix=f"native/{label}/"
            # Hash all native files exactly, including genuine solver logs/decks/FRD.
            for name,meta in rec["files"].items():
                data=n.read(prefix+name)
                if sha(data)!=meta["sha256"] or len(data)!=meta["bytes"]:raise ValueError("Native archive hash mismatch")
            d=records[label];data=m.read("dataset/"+d["file"])
            if sha(data)!=d["sha256"]:raise ValueError("Archived dataset hash mismatch")
            archived=json.loads(n.read(prefix+"provenance.json"))
            g,o=d["geometry"],d["operating"]
            if g!=archived["geometry_parameters"] or o!=archived["operating_parameters"]:raise ValueError("Archived case parameters mismatch")
            deck,generated,_,_,_,_=impact_deck(g,o)
            if deck.encode()!=n.read(prefix+"ccx/job.inp"):raise ValueError("Archived deck mismatch")
            nf=_read_npz(n.read(prefix+"native_fields.npz"));geo=_read_npz(n.read(prefix+"geometry.npz"));ds=_read_npz(data)
            if not np.allclose(ds["query_m"],nf["query_m"],rtol=1e-6,atol=1e-8) or not np.allclose(ds["target"],nf["target"],rtol=1e-6,atol=1e-8):raise ValueError("Native label mismatch")
            out[label]=audit_fields(generated,o,nf,geo)
            if max(out[label]["energy_relative"],out[label]["momentum_final_relative"])>.05:raise ValueError("Native reference failed original admission")
            out[label]["geometry"]=g;out[label]["operating"]=o
        return {"cases":out,"model_sha256":sha(m.read("model/model.pt")),"dataset_manifest_sha256":sha(m.read("dataset/manifest.json")),"split":json.loads(m.read("split_audit.json")),"scope":"Reused actual six archived civil early-contact native cases; no full crash or new label claim."}

def run_native_study_case(g,o,folder,*,axial_refinement=1,time_refinement=1):
    """One native fixed-input sensitivity run; never selected by model results."""
    from .full_car import impact_deck,_admit_native
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase,run_native_case
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    deck,generated,wall,end,gap,tags=impact_deck(g,o,axial_refinement=axial_refinement,time_refinement=time_refinement)
    result=run_native_case(NativeCase(deck,"SI",required_fields=("DISP","VELO","STRESS","FORC","CONTACT")),folder/"ccx",threads=2,timeout=1200.)
    _admit_native(result,g,o,folder,generated,wall,end,gap,tags)
    with np.load(folder/"native_fields.npz",allow_pickle=False) as f,np.load(folder/"geometry.npz",allow_pickle=False) as a:
        d=audit_fields(generated,o,f,a)
    d.update(axial_refinement=axial_refinement,time_refinement=time_refinement,
             production_approved=False,scope="Fixed ordinary civilian early-contact equivalent elastic body, axial-only mesh or time sensitivity; no crashworthiness.")
    (folder/"study.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    return d
