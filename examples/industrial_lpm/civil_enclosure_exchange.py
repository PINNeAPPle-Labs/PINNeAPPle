"""Actual stationary OpenFOAM slot enclosure and grouped LPM."""
from __future__ import annotations
from dataclasses import asdict,replace
import json
import re
from pathlib import Path
import numpy as np
from pinneapple_simulation.numerical_solvers.civil_enclosure_exchange import (
    LIMITATIONS,EnclosureConfig,run_case,load_native,ledger,
)
CASE_NAME="civil_enclosure_exchange"
FIELDS={"u_m_s":"m/s","v_m_s":"m/s","w_m_s":"m/s","pressure_pa":"Pa","temperature_rise_k":"K"}

def config_for(g,o):
    return EnclosureConfig(**g,**o)
def geometry(r):
    i=r["patch_id"]>0
    return r["face_centers_m"][i],r["face_normal"][i]
def targets(c,r):
    return r["centers_m"],np.column_stack((r["velocity_m_s"],r["pressure_pa"],r["temperature_k"]-c.supply_temperature_k))
def simulate_native(g,o,folder,*,config=None):
    c=config_for(g,o) if config is None else config
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    run_case(c,folder/"openfoam");r=load_native(c,folder/"openfoam");d=ledger(c,r)
    if max(d[k] for k in ("local_mass_relative","global_mass_relative","inlet_flow_relative","blocked_wall_flux_relative","local_energy_relative","global_energy_relative","volume_relative","prescribed_heat_relative"))>1e-6 or d["temperature_below_supply_k"]>1e-6:
        raise ValueError("Native stationary enclosure balance failed")
    p,n=geometry(r);q,y=targets(c,r)
    np.savez_compressed(folder/"native_fields.npz",**r,query_m=q,target=y)
    np.savez_compressed(folder/"geometry.npz",points_m=p,normals=n,groups=r["patch_id"][r["patch_id"]>0],boundary_points_m=p)
    (folder/"provenance.json").write_text(json.dumps({"solver":"Actual OpenFOAM v1912 buoyantBoussinesqSimpleFoam controlled laminar beta=0","configuration":asdict(c),"diagnostics":d,"scope":LIMITATIONS,"production_approved":False,"representation":"Actual native 3D slot enclosure face areas/normals, cells U/p converted to Pa, supply-relative T, face phi; independently reconstructed native energy and prescribed panel heat. Full native dictionaries/mesh/fields/logs."},indent=2,allow_nan=False)+"\n")
    return p,n,q,y

def audit_native(path,g,o,q,target,*,config=None):
    c=config_for(g,o) if config is None else config
    with np.load(path,allow_pickle=False) as a:
        r={k:a[k] for k in a.files if k not in ("query_m","target")};q2,y=targets(c,r)
        reread=load_native(c,Path(path).parent/"openfoam")
        for k in r:
            if not np.array_equal(r[k],reread[k]): raise ValueError("Native OpenFOAM archive/replay mismatch: "+k)
        if not np.array_equal(a["query_m"],q2) or not np.array_equal(a["target"],y) or not np.allclose(q,q2,rtol=1e-6,atol=1e-8) or not np.allclose(target,y,rtol=1e-6,atol=1e-8):
            raise ValueError("Native enclosure dataset mismatch")
        return ledger(c,r)
def predicted_ledger(c,predicted):
    if predicted.ndim!=2 or predicted.shape[1]!=5 or not np.all(np.isfinite(predicted)): raise ValueError("Complete finite predicted field required")
    return {"temperature_below_supply_k":float(max(0,-np.min(predicted[:,4])))}

def make(case_name,native_dir):
    import pinneapple as pp
    if case_name!=CASE_NAME: raise ValueError(case_name)
    p=pp.lpm.problem(CASE_NAME,dim=3,title="Civil stationary slot-ventilated fixed-heat-flux enclosure (native OpenFOAM)",domain="civil controlled ventilation laboratory",fields=FIELDS,field_scale=(.055,.055,.055,.08,1.),characteristic_length_m=1.2,tolerance=.1,
        geometry_params={"length_m":(1.05,1.35),"width_m":(.7,.9),"height_m":(.7,.9),"slot_width_fraction":(.4,.6),"slot_height_fraction":(.25,.35)},
        operating_params={"inlet_speed_m_s":(.045,.065),"supply_temperature_k":(291.,295.),"heat_flux_w_m2":(35.,65.),"viscosity_m2_s":(.018,.024),"prandtl":(.65,.78)},
        reference={"name":"Actual steady native OpenFOAM laminar thermal enclosure","implements":"solver","provenance":LIMITATIONS,"licence":"Apache-2.0"})
    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label): raise ValueError("Unsafe label")
        x,n,q,y=simulate_native(spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=x,normals=n,query=q,target=y)
    return p,simulate
def run_convergence(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);r={}
    c=EnclosureConfig()
    for label,n,N,heat in (("coarse",1,600,50.),("medium",2,600,50.),("fine",3,900,50.),("iterations",3,1800,50.),("zero_heat",2,600,0.),("half_heat",2,600,25.)):
        conf=replace(c,n=n,iterations=N,heat_flux_w_m2=heat)
        _,_,q,y=simulate_native({}, {},folder/label,config=conf)
        r[label]=audit_native(folder/label/"native_fields.npz",{}, {},q,y,config=conf);r[label]["native_cells"]=len(q)
    with np.load(folder/"medium"/"native_fields.npz") as a: full=a["target"];q1=a["query_m"]
    with np.load(folder/"half_heat"/"native_fields.npz") as a: half=a["target"];q2=a["query_m"]
    with np.load(folder/"zero_heat"/"native_fields.npz") as a: zero=a["target"]
    if not np.array_equal(q1,q2): raise ValueError("Control mesh mismatch")
    r["half_heat"]["linear_heat_response_relative_l2"]=float(np.linalg.norm(full[:,4]-2*half[:,4])/max(np.linalg.norm(full[:,4]),1e-30))
    r["half_heat"]["velocity_temperature_decoupling_relative_l2"]=float(np.linalg.norm(full[:,:3]-half[:,:3])/max(np.linalg.norm(full[:,:3]),1e-30))
    r["zero_heat"]["exact_uniform_temperature_max_error_k"]=float(np.max(abs(zero[:,4])))
    gates={}
    for k in ("return_heat_w","mean_return_rise_k","peak_rise_k","peak_speed_m_s","max_pressure_pa"):
        a,b=r["medium"][k],r["fine"][k];rel=abs(a-b)/max(abs(b),1e-30)
        gates[k]={"relative_change":rel,"threshold":.05,"passed":rel<=.05}
    (folder/"results.json").write_text(json.dumps({"runs":r,"mesh_sensitivity":gates,"scope":LIMITATIONS},indent=2,allow_nan=False)+"\n")
    return r,gates
