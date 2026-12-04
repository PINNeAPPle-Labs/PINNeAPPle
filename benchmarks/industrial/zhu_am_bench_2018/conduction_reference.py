"""Moving-Gaussian conduction control for NIST AMB2018-02, not the paper's thermal-fluid PINN."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

AMBIENT = 295.0
SOLIDUS = 1563.15
LIQUIDUS = 1623.0
SIGMA_M = 25e-6
RHO = 8440.0
MAT_TEMP = (AMBIENT + SOLIDUS) / 2
CP = .2441 * MAT_TEMP + 338.39
K = 3.e-5 * MAT_TEMP ** 2 - .0366 * MAT_TEMP + 18.588
ALPHA = K/(RHO*CP)
X_CHECK = np.linspace(-.003, .0005, 901)


class GaussianConduction:
    """Integrate the surface Green function in the steady moving-source frame.

    Coordinates (m) are relative to the beam; the solid occupies z >= 0.
    A Gaussian flux has independent x,y standard deviations of SIGMA_M.
    The tau = u**2 transform cancels the integrable surface singularity.
    """

    def __init__(self, velocity, *, order=512, time_horizon=.016):
        if velocity <= 0 or order < 32 or time_horizon <= 0:
            raise ValueError("invalid speed or integration budget")
        nodes, weights = roots_legendre(order)
        s = np.sqrt(time_horizon)/2
        tau = (s*(nodes+1))**2
        self.center_offset = velocity*tau
        self.variance = SIGMA_M**2+2*ALPHA*tau
        self.depth_scale = 4*ALPHA*tau
        self.weight = 4*s*weights/(RHO*CP*np.sqrt(4*np.pi*ALPHA)*2*np.pi*self.variance)

    def temperature(self, x, y=0., z=0., *, absorbed_w):
        if absorbed_w < 0:
            raise ValueError("absorbed power cannot be negative")
        a,b,c = np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float),np.asarray(z,dtype=float))
        if np.any(c<0):
            raise ValueError("depth is positive inward")
        shape = a.shape
        a,b,c = (v.ravel() for v in (a,b,c))
        out = np.empty(a.size)
        for i in range(0,a.size,256):
            sl = slice(i,i+256)
            lateral = ((a[sl,None]+self.center_offset)**2+b[sl,None]**2)/(2*self.variance)
            depth = c[sl,None]**2/self.depth_scale
            out[sl] = AMBIENT+absorbed_w*(np.exp(-lateral-depth)@self.weight)
        return out.reshape(shape)

    def edges(self, absorbed_w, *, z=0.):
        vals = self.temperature(X_CHECK,z=z,absorbed_w=absorbed_w) - SOLIDUS
        active = np.flatnonzero(vals>0.)
        if active.size == 0:
            return None
        if active[0]==0 or active[-1]==len(vals)-1 or np.any(np.diff(active)!=1):
            raise RuntimeError("solidus contour not singly bracketed")
        def eval_point(x):
            return float(self.temperature(x,z=z,absorbed_w=absorbed_w)-SOLIDUS)
        return (brentq(eval_point,X_CHECK[active[0]-1],X_CHECK[active[0]],xtol=1e-12),
                brentq(eval_point,X_CHECK[active[-1]],X_CHECK[active[-1]+1],xtol=1e-12))

    def length_um(self, absorbed_w):
        edges = self.edges(absorbed_w)
        return 0.0 if edges is None else (edges[1]-edges[0])*1e6


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    refpath=Path(__file__).with_name("reference_cases.json")
    ref=json.loads(refpath.read_text())
    cases={c["id"]:c for c in ref["cases"]}
    training=cases["B"]
    t0=perf_counter()
    calib=GaussianConduction(training["speed_m_s"])
    eta=brentq(lambda v: calib.length_um(v*training["power_w"])-training["nist_length_um"],0.,1.,xtol=1e-10)
    rows=[]
    for label,row in cases.items():
        model=GaussianConduction(row["speed_m_s"])
        pwr=eta*row["power_w"]
        length=model.length_um(pwr)
        refined=GaussianConduction(row["speed_m_s"],order=1024,time_horizon=.024).length_um(pwr)
        residual=length-row["nist_length_um"]
        rows.append({"case":label,"role":"fit" if label=="B" else "holdout",
                     "nist_mean_um":row["nist_length_um"],"nist_sample_sd_um":row["nist_std_length_um"],
                     "predicted_um":length,"signed_error_um":residual,
                     "absolute_percent_error":abs(residual)/row["nist_length_um"]*100,
                     "error_divided_by_sample_sd":residual/row["nist_std_length_um"],
                     "integration_refinement_delta_um":abs(length-refined),
                     "raw_peak_surface_grid_k":float(model.temperature(X_CHECK,absorbed_w=pwr).max()),
                     "paper_pinn_um":row["paper_pinn_length_um"]})
    elapsed=perf_counter()-t0
    ledger=EvidenceLedger()
    sig=sha256_json({"cases":ref,"code":Path(__file__).read_text()})
    holdouts=[r for r in rows if r["role"]=="holdout"]
    checks=(
        ("B_calibration",abs(rows[1]["signed_error_um"]),.01,"um"),
        ("integration_refinement",max(r["integration_refinement_delta_um"] for r in rows),1.,"um"),
        ("holdout_A_within_two_sample_sd",abs(holdouts[0]["error_divided_by_sample_sd"]),2.,"sample SD"),
        ("holdout_C_within_two_sample_sd",abs(holdouts[1]["error_divided_by_sample_sd"]),2.,"sample SD"),
        ("peak_inside_solid_phase_property_scope",max(r["raw_peak_surface_grid_k"] for r in rows),LIQUIDUS,"K"),
    )
    for name,val,limit,unit in checks:
        with ledger.run(name,inputs_sha256=sig,tool="conduction_reference.py") as rec:
            rec.outputs={"value":val,"limit":limit,"unit":unit}
            rec.passed=val<=limit
    cpu=platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu=next((ln.split(":",1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")),cpu)
    payload={"scope":"steady conduction only; method-level baseline, not 3D FEM/PINN training replication",
             "absorptivity_B_only":eta,"ambient_k":AMBIENT,"criterion_solidus_k":SOLIDUS,
             "sigma_m":SIGMA_M,"material_evaluation_k":MAT_TEMP,"density_kg_m3":RHO,
             "conductivity_w_mk":K,"heat_capacity_j_kgk":CP,
             "calibration_and_evaluation_seconds":elapsed,"cpu":cpu,"rows":rows,
             "unmeasured_in_this_run":["melt velocity","3D FEM snapshot agreement","cooling rate","energy budget with latent heat","width and depth against matched CBM labels"],
             "evidence":[e.to_dict() for e in ledger.entries]}
    (a.out/"conduction_reference_results.json").write_text(json.dumps(payload,indent=2)+"\n")
    plot(a.out,rows,cases,eta)
    print(json.dumps(payload,indent=2))


def plot(out,rows,cases,eta):
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.8),layout="constrained")
    fig.suptitle("NIST AM-Bench IN625 | conduction-only baseline",weight="bold")
    n = np.arange(3)
    ax[0].errorbar(n-.16,[r["nist_mean_um"] for r in rows],
                   yerr=[r["nist_sample_sd_um"] for r in rows],fmt="o",capsize=4,label="NIST CBM ±1 sample SD")
    ax[0].scatter(n,[r["predicted_um"] for r in rows],marker="D",label="Conduction baseline")
    ax[0].scatter(n+.16,[r["paper_pinn_um"] for r in rows],marker="^",label="Zhu et al. PINN")
    ax[0].set(xticks=n,xticklabels=["A · held out","B · calibration","C · held out"],ylabel="Surface melt-pool length (µm)")
    ax[0].legend(frameon=False,fontsize=8)
    ax[0].grid(axis="y",alpha=.2)
    C=cases["C"]
    lx=np.linspace(-1.1,.18,270)
    zz=np.linspace(0,.25,110)
    X,Z=np.meshgrid(lx,zz,indexing="xy")
    vals=GaussianConduction(C["speed_m_s"]).temperature(X*1e-3,z=Z*1e-3,absorbed_w=C["power_w"]*eta)
    m=ax[1].contourf(X,Z,vals,levels=np.linspace(AMBIENT,2000,26),cmap="inferno",extend="max")
    ax[1].contour(X,Z,vals,levels=[SOLIDUS],colors=["#2cf0fe"],linewidths=2)
    ax[1].invert_yaxis()
    ax[1].set(title="Case C · cyan = solidus; hot core out of scope",xlabel="Distance from beam (mm)",ylabel="Depth into plate (mm)")
    fig.colorbar(m,ax=ax[1],label="Temperature (K; capped display above 2000 K)")
    fig.savefig(out/"nist-amb2018-conduction-baseline.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
