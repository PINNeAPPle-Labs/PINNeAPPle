"""Measured ordinary civil rod inverse study, no field certification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_analysis.inverse_problems.civil_rod_inverse_reference import (
    GROUPS,
    HOLD,
    MODES,
    SEED,
    analytic,
    fit,
    generate,
    physical,
    study,
)
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(name,value,threshold):
    return SurrogateGateResult(name,bool(value<=threshold),float(value),float(threshold)).to_dict()


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    path=out/"data.npz"
    if path.exists():
        raise FileExistsError("refuse overwrite")
    data=generate()
    np.savez_compressed(path,**data)
    ref=study()
    gates=[]
    artifacts={}
    metrics={}
    for mode in MODES:
        native_energy=float(data[mode+"_energy"].max())
        gates.extend([gate(mode+"_energy",native_energy,1e-9),
                      gate(mode+"_mesh_temperature",ref[mode][-1]["temperature_rmse"],.01),
                      gate(mode+"_mesh_flux",ref[mode][-1]["flux_relative"],1e-3)])
        prior=data[mode+"_coeff"][GROUPS["train"]]
        mean=prior.mean(0)
        cov=np.cov(prior,rowvar=False)+.03*np.eye(prior.shape[1])
        # Unknown base temperature column cannot enter inference for base_bc.
        geometry=data["geometry"].copy()
        if mode=="base_bc":
            geometry[:,3]=np.nan
        fits=[fit(mode,data[mode+"_cal"][i],geometry[i],mean,cov) for i in range(20)]
        coeff,postcov,pred,sd,sv=map(np.stack,zip(*fits,strict=True))
        baseline=np.stack([analytic(*physical(mode,mean,g),HOLD[mode])[0] for g in geometry])
        y=data[mode+"_hold"]
        dev=GROUPS["dev"]
        mult=float(np.max(np.abs(pred[dev]-y[dev])/sd[dev]))
        artifacts.update({mode+"_coeff":coeff,mode+"_cov":postcov,mode+"_pred":pred,mode+"_sd":sd,
                          mode+"_sv":sv,mode+"_prior_mean":mean,mode+"_prior_cov":cov,
                          mode+"_dev_multiplier":mult})
        metrics[mode]={}
        for name,ids in GROUPS.items():
            residual=pred[ids]-y[ids]
            covered=np.abs(residual)<=mult*sd[ids]
            metrics[mode][name]={"temperature_rmse_K":float(np.sqrt(np.mean(residual**2))),
                                 "prior_baseline_rmse_K":float(np.sqrt(np.mean((baseline[ids]-y[ids])**2))),
                                 "relative_parameter_rmse":np.sqrt(np.mean((np.exp(coeff[ids]-data[mode+"_coeff"][ids])-1)**2,axis=0)).tolist(),
                                 "mean_predictive_interval_radius_K":float(np.mean(mult*sd[ids])),
                                 "empirical_coverage":float(covered.mean()),
                                 "simultaneous_coverage":float(np.all(covered,axis=1).mean()),
                                 "mean_log_parameter_sd":np.sqrt(np.diagonal(postcov[ids],axis1=1,axis2=2)).mean(0).tolist(),
                                 "data_jacobian_condition_range":[float(np.min(sv[ids,0]/sv[ids,-1])),
                                                                   float(np.max(sv[ids,0]/sv[ids,-1]))]}
        locked=metrics[mode]["locked"]
        gates.extend([gate(mode+"_heldout_vs_prior",locked["temperature_rmse_K"],locked["prior_baseline_rmse_K"]),
                      gate(mode+"_coverage_shortfall",max(0,.9-locked["empirical_coverage"]),.05)])
        if mode=="base_bc":
            ids=GROUPS["locked"]
            tb=geometry[ids,4]+20*np.exp(coeff[ids,1])
            metrics[mode]["locked"]["base_temperature_rmse_K"]=float(np.sqrt(np.mean((tb-data["geometry"][ids,3])**2)))
    gates.extend([SurrogateGateResult("field_reconstruction_experimental",None,detail="Synthetic data only").to_dict(),
                  SurrogateGateResult("global_identifiability",None,detail="Local data sensitivity only; not global uniqueness").to_dict()])
    artifact=out/"inference.npz"
    np.savez_compressed(artifact,**artifacts)
    report={"seed":SEED,"groups":{k:v.tolist() for k,v in GROUPS.items()},"metrics":metrics,
            "mesh_study":ref,"gates":gates,
            "decision":"REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
            "scope":"Civil laboratory 1D conduction with prescribed film. No experimental or industrial approval.",
            "sha256":{"data":digest(path),"inference":digest(artifact)}}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for i,mode in enumerate(MODES):
        g=16
        ax[i].plot(data["nodes_m"][g]*1000,data[mode+"_field"][g],label="native FV")
        ax[i].scatter(HOLD[mode]*data["geometry"][g,1]*1000,artifacts[mode+"_pred"][g],label="held-out predictions")
        ax[i].set(title=mode,xlabel="Axial distance (mm)",ylabel="Temperature (°C)")
        ax[i].legend(fontsize=7)
        rows=ref[mode]
        ax[2].loglog([r["cells"] for r in rows],[r["temperature_rmse"] for r in rows],".-",label=mode)
    ax[2].set(title="Independent mesh convergence",xlabel="Axial cells",ylabel="Temperature RMSE (K)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out/"inference.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
