"""Refined paired work-roll contact of a full strip cross-section.

Full width/thickness, half-length symmetry; two opposing rounded cylindrical
work-roll segments are translated symmetrically in a quasistatic local bite.
Sequential two-face preconditioning and temperature-dependent J2 plasticity.
Friction is stationary Coulomb contact during spread, not rolling rotation/feed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .advanced_mechanics import _cells, _nodes, _set, read_coupon_integration_peeq
from .industrial_geometry import validate_hex
from .rolling_bite import element_faces, mesh_grid

LIMIT = (
    "Full-width/full-thickness half-length symmetric local work-roll bite. "
    "Two curved cylindrical segments translate in normal compression with "
    "optional Coulomb contact. Sequential two-face thermal preconditioning and "
    "finite-strain illustrative J2 plasticity. No roll rotation/feed, continuous "
    "rolling, thermal-mechanical feedback, plastic heating, thermal expansion, "
    "surface heat-transfer contact calibration, grain evolution or production validation."
)


@dataclass(frozen=True)
class RollResolution:
    nx: int = 12
    ny: int = 4
    nz: int = 8
    thermal_steps: int = 30
    mechanical_step: float = .05

    def __post_init__(self):
        if not all(isinstance(v,int) for v in (self.nx,self.ny,self.nz,self.thermal_steps)):
            raise ValueError("integer native mesh and thermal step budget required")
        if (not 6<=self.nx<=48 or not 2<=self.ny<=16 or not 4<=self.nz<=32 or self.ny%2 or self.nz%2
                or not 10<=self.thermal_steps<=160 or not .008<=self.mechanical_step<=.10):
            raise ValueError("outside bounded paired-roll discretization")


@dataclass(frozen=True)
class RollMaterial:
    density_kg_m3: float = 7800.
    heat_capacity_j_kgk: float = 600.
    conductivity_w_mk: float = 35.
    poisson_ratio: float = .30
    young_scale: float = 1.
    yield_scale: float = 1.
    hardening_scale: float = 1.

    def __post_init__(self):
        if not np.isfinite(list(self.__dict__.values())).all() or min(self.__dict__.values())<=0 or self.poisson_ratio>=.5:
            raise ValueError("invalid illustrative thermomechanical material")

    @property
    def curves(self):
        T=np.array([300.,700.,1200.,1500.])
        E=np.array([200e9,150e9,85e9,40e9])*self.young_scale
        Y=np.array([300e6,180e6,70e6,25e6])*self.yield_scale
        H=np.array([600e6,400e6,180e6,80e6])*self.hardening_scale
        return T,E,Y,H


def geometry(g,res=RollResolution()):
    L,W,H,R=(g[k] for k in ("half_length_m","half_width_m","half_thickness_m","roll_radius_m"))
    if not all(np.isfinite([L,W,H,R])) or min(L,W,H,R)<=0 or L>=.8*R:
        raise ValueError("invalid full-cross-section local bite geometry")
    x=np.linspace(0,L,res.nx+1)
    y=np.linspace(-W,W,res.ny+1)
    z=np.linspace(-H,H,res.nz+1)
    strip,si=mesh_grid(np.stack(np.meshgrid(x,y,z,indexing="ij"),axis=-1))
    gap=.001*H
    # Cylindrical segments span the entire strip width, with edge margin.
    # Actual curved solver faces, not a display-only roll.
    tx=np.linspace(0,L*1.05,2*res.nx+1)
    ty=np.linspace(-1.1*W,1.1*W,res.ny+1)
    if tx[-1]>=R:
        raise ValueError("curved tool extent exceeds radius")
    base=H+gap+R-np.sqrt(R**2-tx**2)
    thickness=.10*R
    top_grid=np.stack(np.meshgrid(tx,ty,[0.,thickness],indexing="ij"),axis=-1)
    top_grid[...,2]+=base[:,None,None]
    lower_grid=np.stack(np.meshgrid(tx,ty,[0.,thickness],indexing="ij"),axis=-1)
    lower_grid[...,2]+=-base[:,None,None]-thickness
    upper,ui=mesh_grid(top_grid)
    lower,li=mesh_grid(lower_grid)
    return strip,si,upper,ui,lower,li,gap


def thermal_deck(g,o,res,material):
    strip,si,_,_,_,_,_=geometry(g,res)
    face=element_faces(strip,si[:,:,0])+element_faces(strip,si[:,:,-1])
    step=o["cooling_duration_s"]/res.thermal_steps
    lines=["*HEADING","Full-cross-section two-face strip cooling","*NODE",*_nodes(strip),
        "*ELEMENT, TYPE=DC3D8, ELSET=STRIP",*_cells(strip),"*NSET, NSET=ALLSTRIP",*_set(np.arange(1,len(strip.nodes)+1)),
        "*MATERIAL, NAME=MAT","*DENSITY",str(material.density_kg_m3),
        "*SPECIFIC HEAT",str(material.heat_capacity_j_kgk),"*CONDUCTIVITY",str(material.conductivity_w_mk),
        "*SOLID SECTION, ELSET=STRIP, MATERIAL=MAT","*INITIAL CONDITIONS, TYPE=TEMPERATURE",
        f"ALLSTRIP, {o['initial_temperature_k']}","*STEP, INC=1000","*HEAT TRANSFER",
        f"{step:.12g}, {o['cooling_duration_s']:.12g}, 1e-9, {step:.12g}","*FILM",
        *[f"{s.replace('S','F')}, {o['roll_temperature_k']}, {o['heat_transfer_w_m2k']}" for s in face],
        "*NODE FILE, FREQUENCY=1","NT","*EL FILE, FREQUENCY=1","HFL","*END STEP"]
    return "\n".join(lines)+"\n"


def mechanical_deck(g,o,temperature,res,material):
    strip,si,upper,ui,lower,li,gap=geometry(g,res)
    n=len(strip.nodes);nu=len(upper.nodes);e=len(strip.cells);eu=len(upper.cells)
    temp=np.asarray(temperature,float)
    if temp.shape!=(n,) or not np.isfinite(temp).all():
        raise ValueError("invalid native initial temperatures")
    travel=g["half_thickness_m"]*o["reduction_fraction"]+gap
    T,E,Y,H=material.curves
    elastic=[f"{young:.12g}, {material.poisson_ratio:.12g}, {t:.12g}" for t,young in zip(T,E)]
    plastic=[f"{y+h*p:.12g}, {p:.12g}, {t:.12g}" for t,y,h in zip(T,Y,H) for p in (0.,.05,.15,.4,1.)]
    support=["XSYM, 1, 1, 0","YSYM, 2, 2, 0","ZSYM, 3, 3, 0","UPPER, 1, 2, 0","LOWER, 1, 2, 0"]
    mu=o.get("friction_coefficient",0.)
    if not 0<=mu<=.20 or not .02<=o["reduction_fraction"]<=.2:
        raise ValueError("outside scoped local bite")
    friction=["*FRICTION",f"{mu:.12g}, 2e12"] if mu>0 else []
    step=res.mechanical_step
    lines=["*HEADING","Paired cylindrical work-roll local full-cross-section indentation","*NODE",
        *_nodes(strip),*_nodes(upper,n),*_nodes(lower,n+nu),
        "*ELEMENT, TYPE=C3D8, ELSET=COUPON",*_cells(strip),
        "*ELEMENT, TYPE=C3D8, ELSET=TOPTOOL",*_cells(upper,n,e),
        "*ELEMENT, TYPE=C3D8, ELSET=LOWTOOL",*_cells(lower,n+nu,e+eu),
        "*NSET, NSET=XSYM",*_set(si[0].ravel()),"*NSET, NSET=YSYM",*_set(si[:,res.ny//2,:].ravel()),
        "*NSET, NSET=ZSYM",*_set(si[:,:,res.nz//2].ravel()),
        "*NSET, NSET=UPPER",*_set(ui.ravel()+n),"*NSET, NSET=LOWER",*_set(li.ravel()+n+nu),
        "*MATERIAL, NAME=MAT","*ELASTIC",*elastic,"*PLASTIC, HARDENING=ISOTROPIC",*plastic,
        "*MATERIAL, NAME=TOOL","*ELASTIC","210e9, .3",
        "*SOLID SECTION, ELSET=COUPON, MATERIAL=MAT","*SOLID SECTION, ELSET=TOPTOOL, MATERIAL=TOOL",
        "*SOLID SECTION, ELSET=LOWTOOL, MATERIAL=TOOL",
        "*SURFACE, NAME=UPMASTER, TYPE=ELEMENT",*element_faces(upper,ui[:,:,0],e),
        "*SURFACE, NAME=LUMASTER, TYPE=ELEMENT",*element_faces(lower,li[:,:,-1],e+eu),
        "*SURFACE, NAME=UPSLAVE, TYPE=ELEMENT",*element_faces(strip,si[:,:,-1]),
        "*SURFACE, NAME=LUSLAVE, TYPE=ELEMENT",*element_faces(strip,si[:,:,0]),
        "*SURFACE INTERACTION, NAME=LAW","*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR","2e13",*friction,
        "*CONTACT PAIR, INTERACTION=LAW, TYPE=SURFACE TO SURFACE","UPSLAVE, UPMASTER",
        "*CONTACT PAIR, INTERACTION=LAW, TYPE=SURFACE TO SURFACE","LUSLAVE, LUMASTER",
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE",*[f"{i+1}, {t:.12g}" for i,t in enumerate(temp)],
        f"UPPER, {o['roll_temperature_k']}",f"LOWER, {o['roll_temperature_k']}",
        "*BOUNDARY",*support,
        "*STEP, NLGEOM, INC=1000","*STATIC",f"{step/2:.12g}, 1., 1e-9, {step:.12g}",
        "*BOUNDARY",f"UPPER, 3, 3, {-travel:.12g}",f"LOWER, 3, 3, {travel:.12g}",
        "*TEMPERATURE",*[f"{i+1}, {t:.12g}" for i,t in enumerate(temp)],
        f"UPPER, {o['roll_temperature_k']}",f"LOWER, {o['roll_temperature_k']}",
        "*NODE FILE, FREQUENCY=1","U, RF","*EL FILE, FREQUENCY=1","S, PE",
        "*EL PRINT, ELSET=COUPON, FREQUENCY=1","PEEQ",
        "*CONTACT FILE, FREQUENCY=1","CDISP, CSTRESS","*END STEP"]
    return "\n".join(lines)+"\n",travel


def verify_mesh(native,*meshes):
    """Match native FRD coordinates and connectivity of all independent solids."""
    points=np.vstack([m.nodes for m in meshes])
    ids=native.frd.node_ids
    if set(ids.tolist())!=set(range(1,len(points)+1)) or not np.allclose(native.frd.coordinates,points[ids-1],rtol=8e-6,atol=1e-8):
        raise ValueError("native paired-roll node mismatch")
    offset=0
    expected=[]
    for mesh in meshes:
        expected.extend(mesh.cells+offset+1)
        offset+=len(mesh.nodes)
    if {tuple(sorted(v)) for v in expected}!={tuple(sorted(e.node_ids)) for e in native.frd.elements}:
        raise ValueError("native paired-roll topology mismatch")


def thermal_balance(mesh,si,g,o,material,time,temps):
    energy=(temps[:,mesh.cells].mean(2)*mesh.volumes).sum(1)*material.density_kg_m3*material.heat_capacity_j_kgk
    area=2*g["half_width_m"]*g["half_length_m"]/(si.shape[0]-1)/(si.shape[1]-1)
    rate=np.zeros(len(time))
    for k in (0,-1):
        ids=si[:,:,k]-1
        quads=np.asarray([[ids[i,j],ids[i+1,j],ids[i+1,j+1],ids[i,j+1]]
                          for i in range(ids.shape[0]-1) for j in range(ids.shape[1]-1)])
        rate+=(temps[:,quads].mean(2)-o["roll_temperature_k"]).sum(1)*area*o["heat_transfer_w_m2k"]
    out=np.r_[0.,np.cumsum(np.diff(time)*.5*(rate[:-1]+rate[1:]))]
    residual=float(np.max(abs(energy-energy[0]+out))/max(out[-1],1e-12))
    return residual, out


def simulate_native(g,o,folder,res=RollResolution(),material=RollMaterial()):
    from pinneapple_simulation.external_solvers.calculix.native import NativeCase,run_native_case
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    mesh,si,upper,ui,lower,li,gap=geometry(g,res)
    n=len(mesh.nodes);nu=len(upper.nodes)
    ids=np.arange(1,n+1);all_ids=np.arange(1,n+nu+len(lower.nodes)+1)
    thermal=run_native_case(NativeCase(thermal_deck(g,o,res,material),"SI",required_fields=("NDTEMP",)),folder/"thermal",timeout=240)
    verify_mesh(thermal,mesh)
    frames=[v for v in thermal.frd.fields if v.name=="NDTEMP"]
    time=np.r_[0.,[v.abscissa for v in frames]]
    temp=np.vstack((np.full(n,o["initial_temperature_k"]),[v.aligned(ids).ravel() for v in frames]))
    heat_err,out=thermal_balance(mesh,si,g,o,material,time,temp)
    if (not np.all(np.diff(time)>0) or not np.isclose(time[-1],o["cooling_duration_s"],rtol=1e-5)
        or heat_err>.025 or not np.isfinite(temp).all()
        or np.any(temp<o["roll_temperature_k"]-1e-3)
        or np.any(temp>o["initial_temperature_k"]+.003*(o["initial_temperature_k"]-o["roll_temperature_k"]))):
        raise ValueError(f"paired-roll native heat screen failed {heat_err}")
    deck,travel=mechanical_deck(g,o,temp[-1],res,material)
    native=run_native_case(NativeCase(deck,"SI",required_fields=("DISP","FORC","STRESS","PE","CONTACT")),folder/"ccx",timeout=300)
    verify_mesh(native,mesh,upper,lower)
    u=native.field("DISP").aligned(all_ids);f=native.field("FORC").aligned(all_ids)
    stress=native.field("STRESS")
    sv=stress.aligned(ids)
    contact=native.field("CONTACT")
    raw=contact.aligned(ids,require_complete=False)
    reported=np.isfinite(raw)
    cv=np.where(reported,raw,0.)
    cp=cv[:,contact.components.index("CPRESS")]
    times=np.array([v.abscissa for v in native.frd.fields if v.name=="DISP"])
    gp=read_coupon_integration_peeq((native.workdir/"job.dat").read_text(),len(mesh.cells),times)
    Ftop=f[n:n+nu,2].sum();Fbottom=f[n+nu:,2].sum()
    force=float(abs(Ftop+Fbottom)/max(abs(Ftop),abs(Fbottom),1.))
    if (not np.allclose(u[n:n+nu,2],-travel,rtol=2e-4,atol=1e-9)
        or not np.allclose(u[n+nu:,2],travel,rtol=2e-4,atol=1e-9)
        or not np.isclose(times[-1],1.) or Ftop>=0 or Fbottom<=0 or force>.03
        or gp[-1].max()<=0 or cp[si[:,:,0].ravel()-1].max()<=0 or cp[si[:,:,-1].ravel()-1].max()<=0):
        raise ValueError(f"paired-roll native contact/force screen failed {Ftop=} {Fbottom=} {force=}")
    shear=np.hypot(cv[:,contact.components.index("CSHEAR1")],cv[:,contact.components.index("CSHEAR2")])
    deformed=validate_hex(mesh.nodes+u[:n],mesh.cells)
    query=mesh.nodes[mesh.cells].mean(1)
    target=np.column_stack((temp[-1,mesh.cells].mean(1),u[:n,2][mesh.cells].mean(1),
                           gp[-1].mean(1),sv[:,stress.components.index("SZZ")][mesh.cells].mean(1)))
    if not np.isfinite(target).all():
        raise ValueError("nonfinite paired-roll target")
    mesh.export(folder);upper.export(folder/"upper_roll");lower.export(folder/"lower_roll");deformed.export(folder/"deformed_strip")
    np.savez_compressed(folder/"native_fields.npz",query_m=query,target=target,thermal_time_s=time,
        thermal_temperature_k=temp,mechanical_time=times,displacement_m=u,nodal_force_n=f,
        nodal_stress_pa=sv,stress_components=np.array(stress.components),integration_peeq=gp,
        contact=cv,contact_reported=reported,contact_components=np.array(contact.components),thermal_outflow_j=out)
    peeq=gp[-1].mean(1)
    provenance={"solver":"CalculiX DC3D8 + nonlinear C3D8 paired rounded work-roll static contact",
        "scope":LIMIT,"geometry":g,"operating":o,"resolution":asdict(res),"material":asdict(material),
        "thermal_manifest":thermal.manifest,"mechanical_manifest":native.manifest,
        "thermal_balance_relative":heat_err,"force_balance_relative":force,
        "half_length_upper_force_n":float(Ftop),"half_length_lower_force_n":float(Fbottom),
        "full_symmetric_upper_force_magnitude_n":float(-2*Ftop),
        "mean_temperature_k":float(np.average(temp[-1,mesh.cells].mean(1),weights=mesh.volumes)),
        "volume_mean_integration_peeq":float(np.average(peeq,weights=mesh.volumes)),
        "max_integration_peeq":float(gp[-1].max()),"max_contact_pressure_pa":float(cp.max()),
        "max_contact_shear_pa":float(shear.max()),"thermal_outflow_j":float(out[-1]),
        "query":"Undeformed strip cell centres; thermal, displacement, and nodal stress shape-function centres, integration-point mean PEEQ",
        "production_approved":False}
    (folder/"provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    return mesh,query,target
