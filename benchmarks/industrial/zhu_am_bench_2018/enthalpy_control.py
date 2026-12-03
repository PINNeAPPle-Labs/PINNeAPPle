"""Conservative thermal-only enthalpy control, not the Zhu et al. fluid PINN."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import erf

from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

T0, TS, TL = 295., 1563.15, 1623.
RHO, LATENT, KL = 8440., 290_000., 30.078
SIGMA = 25e-6
CP0, CP1, CPL = 338.39, .2441, 709.25
HS = CP0*(TS-T0)+.5*CP1*(TS**2-T0**2)
CPM = CP0+CP1*TS+LATENT/(TL-TS)
HL = HS+CPM*(TL-TS)


@njit
def temp_from_h(h):
    if h >= HL:
        return TL+(h-HL)/CPL
    if h >= HS:
        return TS+(h-HS)/CPM
    c=CP0+CP1*T0
    return T0+2*h/(c+math.sqrt(c*c+2*CP1*h))


@njit
def conductivity(t):
    solid=3.e-5*t*t-.0366*t+18.588
    if t<=TS:
        return solid
    if t>=TL:
        return KL
    w=(t-TS)/(TL-TS)
    ks=3.e-5*TS**2-.0366*TS+18.588
    return (1-w)*ks+w*KL


@njit
def march(nx,ny,nz,dx,dy,dz,speed,source,dt,steps):
    h=np.zeros((nx,ny,nz))
    hh=np.empty_like(h)
    T=np.empty_like(h)
    K=np.empty_like(h)
    previous=0.
    inflow=float(source.sum()*dx*dy)
    loss=0.
    for n in range(steps):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    a=temp_from_h(h[i,j,k])
                    T[i,j,k]=a
                    K[i,j,k]=conductivity(a)
        loss=0.
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    t,kk=T[i,j,k],K[i,j,k]
                    diff=0.
                    if i>0:
                        diff+=.5*(kk+K[i-1,j,k])*(T[i-1,j,k]-t)/dx**2
                    else:
                        loss+=RHO*speed*h[i,j,k]*dy*dz
                    if i<nx-1:
                        diff+=.5*(kk+K[i+1,j,k])*(T[i+1,j,k]-t)/dx**2
                        adv=speed*(h[i+1,j,k]-h[i,j,k])/dx
                    else:
                        diff+=2*kk*(T0-t)/dx**2
                        adv=-speed*h[i,j,k]/dx
                        loss+=2*kk*(t-T0)*dy*dz/dx
                    if j>0:
                        diff+=.5*(kk+K[i,j-1,k])*(T[i,j-1,k]-t)/dy**2
                    if j<ny-1:
                        diff+=.5*(kk+K[i,j+1,k])*(T[i,j+1,k]-t)/dy**2
                    else:
                        diff+=2*kk*(T0-t)/dy**2
                        loss+=2*kk*(t-T0)*dx*dz/dy
                    if k==0:
                        diff+=source[i,j]/dz
                    else:
                        diff+=.5*(kk+K[i,j,k-1])*(T[i,j,k-1]-t)/dz**2
                    if k<nz-1:
                        diff+=.5*(kk+K[i,j,k+1])*(T[i,j,k+1]-t)/dz**2
                    else:
                        diff+=2*kk*(T0-t)/dz**2
                        loss+=2*kk*(t-T0)*dx*dy/dz
                    hh[i,j,k]=h[i,j,k]+dt*(adv+diff/RHO)
        if n==steps-1:
            previous=h.sum()
        h,hh=hh,h
    storage=RHO*dx*dy*dz*(h.sum()-previous)/dt
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                T[i,j,k]=temp_from_h(h[i,j,k])
    return T,inflow,loss,storage


@dataclass
class Grid:
    spacing: float

    def solve(self, v, absorbed_w, duration=.010):
        h=self.spacing
        # Cell centers; z=0 and y=0 are faces. Locations measured from beam center.
        nx,ny,nz=[math.ceil(a/h-1e-10) for a in (.0028,.00024,.00032)]
        x0=-.0023
        xx=x0+np.arange(nx+1)*h
        yy=np.arange(ny+1)*h
        norm=SIGMA*np.sqrt(2)
        # Exact integration of Gaussian over each top cell, including the symmetry half.
        source=absorbed_w*.25*np.outer(np.diff(erf(xx/norm)),np.diff(erf(yy/norm)))/h**2
        dt=.78/(9*KL/(RHO*(CP0+CP1*T0)*h*h)+v/h)
        steps=math.ceil(duration/dt)
        T,power,outflow,stored=march(nx,ny,nz,h,h,h,v,source,duration/steps,steps)
        if not np.isfinite(T).all() or np.min(T)<T0-1e-5:
            raise RuntimeError("failed positivity/finite check")
        x=xx[:-1]+h/2
        surf=T[:,0,0]+source[:,0]*h/(2*np.vectorize(conductivity)(T[:,0,0]))
        edges=np.where(np.diff(np.signbit(surf-TS)))[0]
        if not len(edges):
            length=0.
        elif len(edges)==2 and edges[0]!=0 and edges[1]<len(surf)-2:
            roots=x[edges]+h*(TS-surf[edges])/(surf[edges+1]-surf[edges])
            length=float(np.diff(roots)[0]*1e6)
        else:
            raise RuntimeError("melt region not singly bracketed")
        return {"temperature":T,"x":x,"solidus_length_um":length,
                "peak_surface_k":float(surf.max()),"peak_cell_k":float(T.max()),
                "power_in_half_w":float(power),"boundary_outflow_half_w":float(outflow),
                "storage_rate_half_w":float(stored),
                "energy_closure_residual_w":float(power-outflow-stored),"steps":steps,
                "shape":list(T.shape),"dt_s":duration/steps}


def run(grid, cases):
    b=cases["B"]
    def err(f):
        return grid.solve(b["speed_m_s"],f*b["power_w"])["solidus_length_um"]-b["nist_length_um"]
    eta=brentq(err,.015,.95,xtol=2e-5)
    rows={}
    for name,c in cases.items():
        val=grid.solve(c["speed_m_s"],eta*c["power_w"])
        val["signed_error_um"]=val["solidus_length_um"]-c["nist_length_um"]
        val["percent_abs_error"]=abs(val["signed_error_um"])/c["nist_length_um"]*100
        val["role"]="calibration" if name=="B" else "held-out condition"
        rows[name]=val
    return eta,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    refs=json.loads(Path(__file__).with_name("reference_cases.json").read_text())
    cases={c["id"]:c for c in refs["cases"]}
    t0=time.perf_counter()
    fit={}
    cfields={}
    for h in (24e-6,16e-6):
        eta,rows=run(Grid(h),cases)
        key=str(round(1e6*h))
        fit[key]={"effective_absorptivity":eta,"cases":{k:{n:v for n,v in r.items() if n not in ("temperature","x")} for k,r in rows.items()}}
        cfields[key]=rows["C"]
        print("grid",key,"µm",eta,[(k,r["solidus_length_um"],r["peak_surface_k"]) for k,r in rows.items()],flush=True)
    seconds=time.perf_counter()-t0
    ledger=EvidenceLedger()
    inp=sha256_json({"reference":refs,"runner":Path(__file__).read_text()})
    fine=fit["16"]["cases"]
    coarse=fit["24"]["cases"]
    peak=max(r["peak_surface_k"] for r in fine.values())
    for key,value,limit,unit in [
        ("B_calibration",abs(fine["B"]["signed_error_um"]),.2,"um"),
        ("discrete_energy_closure",max(abs(r["energy_closure_residual_w"]) for r in fine.values()),.01,"W, half-domain"),
        ("steady_final_storage",max(abs(r["storage_rate_half_w"]/r["power_in_half_w"]) for r in fine.values()),.02,"relative"),
        ("heldout_mesh_change",max(abs(fine[k]["solidus_length_um"]-coarse[k]["solidus_length_um"]) for k in ("A","C")),25.,"um"),
        ("near_source_temperature_applicability",peak,3500.,"K, diagnostic ceiling; not an alloy property"),
    ]:
        with ledger.run(key,inputs_sha256=inp,tool="enthalpy_control.py") as rec:
            rec.outputs={"value":value,"limit":limit,"unit":unit}
            rec.passed=value<=limit
    payload={"scope":"Conservative 3D thermal-only finite-volume control; not the coupled PINN or a measured temperature field",
             "fit":fit,"phase_constants":{"ambient_k":T0,"solidus_k":TS,"liquidus_k":TL,"latent_j_kg":LATENT},
             "duration_s":.010,"threads":1,"elapsed_s_including_jit":seconds,"evidence":[v.to_dict() for v in ledger.entries]}
    (a.out/"enthalpy_control_results.json").write_text(json.dumps(payload,indent=2)+"\n")
    render(a.out,cases,fit,cfields["16"])


def render(out,cases,fit,c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11.2,4.1),layout="constrained")
    fig.suptitle("NIST AM-Bench | 3D thermal-only enthalpy control",weight="bold")
    ix=np.arange(3)
    ax[0].errorbar(ix-.15,[cases[k]["nist_length_um"] for k in cases],yerr=[cases[k]["nist_std_length_um"] for k in cases],fmt="o",capsize=4,label="NIST CBM ± sample SD")
    for mesh,marker,shift in [("24","s",0.),("16","D",.15)]:
        ax[0].scatter(ix+shift,[r["solidus_length_um"] for r in fit[mesh]["cases"].values()],marker=marker,label=f"Enthalpy, {mesh} µm cells")
    ax[0].set(xticks=ix,xticklabels=["A · held out","B · calibrated","C · held out"],ylabel="Surface length (µm)")
    ax[0].legend(fontsize=8)
    ax[0].grid(axis="y",alpha=.2)
    field=c["temperature"][:,0,:]
    x=c["x"]*1e3
    z=(np.arange(field.shape[1])+.5)*.016
    m=ax[1].contourf(x,z,field.T,levels=np.linspace(T0,2000,27),extend="max",cmap="inferno")
    ax[1].contour(x,z,field.T,levels=[TS],colors=["#35ecfc"],linewidths=1.4)
    ax[1].set(xlim=(-1.1,.18),xlabel="Distance from beam (mm)",ylabel="Depth (mm)",title="Case C · modeled section; cyan = solidus")
    ax[1].invert_yaxis()
    fig.colorbar(m,ax=ax[1],label="Temperature (K), display capped at 2000 K")
    fig.savefig(out/"nist-amb2018-enthalpy-control.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
