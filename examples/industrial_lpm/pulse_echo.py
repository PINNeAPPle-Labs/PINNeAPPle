"""Native virtual pulse-echo campaign; physically located sensor feature targets."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pinneapple_simulation.numerical_solvers.pulse_echo import (
    LIMITATIONS,
    PulseEchoConfig,
    echo_features,
    material,
    solve_shot,
    timestep,
    waveform,
)

CASE_NAME = "civil_virtual_pulse_echo"
FIELDS = {"echo_peak_pa": "Pa", "echo_peak_time_s": "s", "echo_rms_pa": "Pa"}


def config_for(g, o):
    return PulseEchoConfig(**g, **o)


def geometry(c):
    """Actual 2-D outer and stair-stepped material-interface segments."""
    _, _, mask = material(c)
    dx, dz = c.spacing
    edges, normals = [], []
    def face(a, b, normal):
        edges.append((a,b))
        normals.append(normal)
    for i in range(c.nx):
        face((i*dx,0),((i+1)*dx,0),(0,-1))
        face((i*dx,c.depth_m),((i+1)*dx,c.depth_m),(0,1))
    for j in range(c.nz):
        face((0,j*dz),(0,(j+1)*dz),(-1,0))
        face((c.width_m,j*dz),(c.width_m,(j+1)*dz),(1,0))
    for i,j in np.argwhere(mask):
        for di,dj,normal in ((-1,0,(-1,0)),(1,0,(1,0)),(0,-1,(0,-1)),(0,1,(0,1))):
            if not mask[i+di,j+dj]:
                x=(i+(di==1))*dx
                z=(j+(dj==1))*dz
                if di:
                    face((x,j*dz),(x,(j+1)*dz),normal)
                else:
                    face((i*dx,z),((i+1)*dx,z),normal)
    edges=np.asarray(edges)
    return edges, edges.mean(1), np.asarray(normals)


def query_for(c):
    x,z=c.axes
    i=c.transducer_indices
    return np.column_stack((x[i[:,0]],z[i[:,1]]))


def simulate_native(g,o,folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    c=config_for(g,o)
    idx=c.transducer_indices
    centre=len(idx)//2
    defect=[]
    baseline=[]
    for i,probe in enumerate(idx):
        stride=8 if i==centre else 0
        defect.append(solve_shot(c,probe,[probe],snapshot_stride=stride))
        baseline.append(solve_shot(c,probe,[probe],homogeneous=True,snapshot_stride=stride))
    t=defect[0].time_s
    d=np.stack([s.receiver_pa[:,0] for s in defect])
    b=np.stack([s.receiver_pa[:,0] for s in baseline])
    q=query_for(c)
    y=echo_features(c,t,d,b)
    p=np.stack([[s.compressive_energy_j_m for s in shots] for shots in (defect,baseline)])
    k=np.stack([[s.mixed_kinetic_energy_j_m for s in shots] for shots in (defect,baseline)])
    work=np.stack([[s.cumulative_work_j_m for s in shots] for shots in (defect,baseline)])
    energy=p+k
    error=float(np.max(np.max(abs(energy-work),axis=-1)/np.maximum(np.max(abs(work),axis=-1),1e-20)))
    edges,points,normals=geometry(c)
    rho,K,mask=material(c)
    np.savez_compressed(folder/"geometry.npz", edges_m=edges,points_m=points,normals=normals,
                        density_kg_m3=rho,bulk_modulus_pa=K,inclusion_mask=mask)
    np.savez_compressed(folder/"native_fields.npz",time_s=t,query_m=q,target=y,
                        defect_pa=d,baseline_pa=b,compressive_energy_j_m=p,mixed_kinetic_energy_j_m=k,
                        cumulative_work_j_m=work,source_rate_pa_s=defect[0].source_rate_pa_s,
                        centre_snapshot_index=defect[centre].snapshot_index,
                        centre_pressure_pa=defect[centre].pressure_snapshots_pa,
                        centre_reference_pressure_pa=baseline[centre].pressure_snapshots_pa)
    (folder/"provenance.json").write_text(json.dumps({
        "solver":"PINNeAPPle staggered pressure/particle-velocity FDTD",
        "configuration":asdict(c),"scope":LIMITATIONS,"max_relative_discrete_energy_residual":error,
        "query":"Physical 2-D monostatic probe aperture centres; one feature vector per independent native shot, not time or image pixels.",
        "feature_window":"Differential trace after source-blanking delay, with rigid-wall/multipath echoes retained; peak time is peak of this window, not validated direct defect time of flight.",
        "production_approved":False},indent=2,allow_nan=False)+"\n")
    return points,normals,q,y


def audit_native(path,g,o,q,target):
    """Independent source-work identity and exact reconstruction of shot features."""
    c=config_for(g,o)
    with np.load(path,allow_pickle=False) as a:
        t=a["time_s"]
        d=a["defect_pa"]
        b=a["baseline_pa"]
        p=a["compressive_energy_j_m"]
        k=a["mixed_kinetic_energy_j_m"]
        work=a["cumulative_work_j_m"]
        source=a["source_rate_pa_s"]
        dt,n=timestep(c)
        if (not np.allclose(t,np.arange(n+1)*dt,rtol=1e-10,atol=1e-15)
                or d.shape!=(c.transducers,n+1) or b.shape!=d.shape
                or any(v.shape!=(2,c.transducers,n+1) for v in (p,k,work))
                or not all(np.isfinite(v).all() for v in (d,b,p,k,work,source))
                or not np.allclose(source,waveform(c,t[:-1]+.5*dt),rtol=1e-10)
                or np.any(p<0)):
            raise ValueError("native acoustic history invalid")
        reconstructed=echo_features(c,t,d,b)
        if not np.allclose(q,query_for(c),rtol=1e-6,atol=1e-8) or not np.allclose(target,reconstructed,rtol=1e-6,atol=1e-10):
            raise ValueError("native acoustic target reconstruction mismatch")
        # The source and receiver share the normalized aperture in homogeneous
        # background; reconstruct work solely from independently stored pressure
        # traces and the declared source driving time function.
        traces=np.stack((d,b))
        dx,dz=c.spacing
        increments=.5*dt*dx*dz*source[None,None,:]*(traces[:,:,1:]+traces[:,:,:-1])/(c.background_density_kg_m3*c.background_speed_m_s**2)
        ledger=np.concatenate((np.zeros((2,c.transducers,1)),np.cumsum(increments,axis=-1)),axis=-1)
        denom=np.maximum(np.max(abs(ledger),axis=-1),1e-20)
        work_error=float(np.max(np.max(abs(ledger-work),axis=-1)/denom))
        energy_error=float(np.max(np.max(abs(p+k-ledger),axis=-1)/denom))
        if np.min((p+k)/denom[...,None])<-1e-10:
            raise ValueError("negative discrete wave energy")
        # Re-run the centre shot to check its archived field snapshots and raw
        # sensor history against the actual input material and wave propagation.
        centre=c.transducers//2
        probe=c.transducer_indices[centre]
        for homogeneous,trace,key in ((False,d,"centre_pressure_pa"),(True,b,"centre_reference_pressure_pa")):
            replay=solve_shot(c,probe,[probe],homogeneous=homogeneous,snapshot_stride=8)
            if (not np.array_equal(a["centre_snapshot_index"],replay.snapshot_index)
                    or not np.allclose(a[key],replay.pressure_snapshots_pa,rtol=1e-9,atol=1e-9)
                    or not np.allclose(trace[centre],replay.receiver_pa[:,0],rtol=1e-9,atol=1e-9)):
                raise ValueError("native acoustic field replay mismatch")
        return work_error, energy_error


def make(case_name,native_dir):
    import pinneapple as pp
    if case_name!=CASE_NAME:
        raise ValueError(case_name)
    p=pp.lpm.problem(CASE_NAME,dim=2,title="Civil virtual pulse-echo coupon",domain="civil non-destructive inspection",
        fields=FIELDS,field_scale=(1e4,16e-6,1e4),characteristic_length_m=.06,
        geometry_params={"width_m":(.054,.066),"depth_m":(.027,.033),"defect_x_fraction":(.38,.62),
                         "defect_depth_fraction":(.40,.58),"defect_radius_m":(.0025,.0038)},
        operating_params={"background_speed_m_s":(4800.,5200.),"inclusion_speed_ratio":(.68,.85),
                           "inclusion_density_ratio":(.35,.65),"frequency_hz":(650000.,750000.),
                           "source_amplitude_pa":(8e4,1.2e5)},tolerance=.2,
        reference={"name":"Native heterogeneous pressure/velocity FDTD","implements":"solver",
                   "provenance":LIMITATIONS,"licence":"Apache-2.0"})
    def simulate(spec):
        p.validate_parameters(spec)
        if not re.fullmatch(r"custom-\d{7}",spec.label):
            raise ValueError("unsafe native label")
        points,normals,q,t=simulate_native(spec.geometry,spec.operating,Path(native_dir)/spec.label)
        return pp.lpm.case(spec,points=points,normals=normals,query=q,target=t)
    return p,simulate
