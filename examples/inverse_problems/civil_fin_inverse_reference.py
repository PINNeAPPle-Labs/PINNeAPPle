"""Civil laboratory fin inverse measurement audit; no industrial certification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_analysis.inverse_problems.civil_fin_inverse_reference import (
    GROUPS,
    HOLD,
    SEED,
    analytic,
    generate,
    posterior,
    study,
    train_prior,
)
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult

MODES=("h_known_k","hk_temp","hk_flux")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gate(name,value,threshold):
    return SurrogateGateResult(name,bool(value<=threshold),float(value),float(threshold)).to_dict()


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data=generate()
    data_path=out/"data.npz"
    if data_path.exists():
        raise FileExistsError("refuse overwrite")
    # Native axial mesh; analytical circular section geometry, not 3D CAD.
    data["nodes_m"]=data["geometry"][:,1,None]*data["coordinate"]
    data["connectivity"]=np.column_stack([np.arange(256),np.arange(1,257)])
    np.savez_compressed(data_path,**data)
    mean,cov=train_prior(data["theta"][GROUPS["train"]])
    ref=study()
    ref["grid_study"]={}
    metrics={}
    artifacts={"prior_mean":mean,"prior_cov":cov}
    gates=[gate("native_energy",float(data["balance"].max()),1e-9),
           gate("analytic_fine_temperature",ref["mesh"][-1]["temp_rmse"],.01),
           gate("analytic_fine_flux",ref["mesh"][-1]["flux_relative"],1e-3),
           gate("temperature_scale_ambiguity",ref["scaled_temperature_max_delta"],1e-10),
           gate("flux_scale_observable",abs(ref["scaled_flux_ratio"]-2),1e-10)]
    for mode in MODES:
        def fit(i,points=121,mode=mode):
            return posterior(data["calibration"][i],data["flux_observed"][i],data["geometry"][i],
                             mean,cov,mode,known_k=np.exp(data["theta"][i,1]) if mode=="h_known_k" else None,
                             points=points)
        grid=[fit(0,p) for p in (61,121,241)]
        delta=float(np.linalg.norm(grid[-2]["mean"]-grid[-1]["mean"]))
        ref["grid_study"][mode]={"mean_log_parameters":[p["mean"].tolist() for p in grid],"last_delta":delta}
        gates.append(gate(mode+"_training_grid_refinement",delta,.02))
        fits=[fit(i) for i in range(20)]
        estimates=np.stack([p["mean"] for p in fits])
        covariance=np.stack([p["cov"] for p in fits])
        pred=np.stack([p["pred"] for p in fits])
        sd=np.stack([p["sd"] for p in fits])
        target=np.column_stack([data["holdout"],data["flux_holdout"]])
        baseline=[]
        for i,g in enumerate(data["geometry"]):
            h,k=np.exp(mean)
            if mode=="h_known_k":
                k=np.exp(data["theta"][i,1])
            t,q=analytic(h,k,*g,HOLD)
            baseline.append(np.r_[t,q])
        baseline=np.asarray(baseline)
        dev=GROUPS["dev"]
        # Four independent dev groups only; empirical maximum standardized residual, not nominal guarantee.
        multiplier=float(np.max(np.abs(pred[dev]-target[dev])/sd[dev]))
        artifacts.update({mode+"_log_parameters":estimates,mode+"_cov":covariance,
                          mode+"_pred":pred,mode+"_sd":sd,mode+"_dev_multiplier":multiplier})
        metrics[mode]={}
        for group,ids in GROUPS.items():
            err=pred[ids]-target[ids]
            berr=baseline[ids]-target[ids]
            coverage=np.abs(err)<=multiplier*sd[ids]
            metrics[mode][group]={"temperature_rmse_K":float(np.sqrt(np.mean(err[:,:5]**2))),
                                  "flux_rmse_W":float(np.sqrt(np.mean(err[:,5]**2))),
                                  "baseline_temperature_rmse_K":float(np.sqrt(np.mean(berr[:,:5]**2))),
                                  "baseline_flux_rmse_W":float(np.sqrt(np.mean(berr[:,5]**2))),
                                  "parameter_relative_rmse":np.sqrt(np.mean((np.exp(estimates[ids]-data["theta"][ids])-1)**2,axis=0)).tolist(),
                                  "log_parameter_sd":np.sqrt(np.diagonal(covariance[ids],axis1=1,axis2=2)).mean(0).tolist(),
                                  "empirical_coverage":float(coverage.mean()),
                                  "simultaneous_coverage":float(np.all(coverage,axis=1).mean()),
                                  "mean_temperature_interval_radius_K":float(np.mean(multiplier*sd[ids,:5])),
                                  "mean_flux_interval_radius_W":float(np.mean(multiplier*sd[ids,5]))}
        v=metrics[mode]["locked"]
        gates.extend([gate(mode+"_temperature_vs_prior",v["temperature_rmse_K"],v["baseline_temperature_rmse_K"]),
                      gate(mode+"_flux_vs_prior",v["flux_rmse_W"],v["baseline_flux_rmse_W"]),
                      gate(mode+"_coverage_shortfall",max(0,.9-v["empirical_coverage"]),.05)])
    gates.extend([SurrogateGateResult("hk_temperature_only_separate_identification",None,
                                      detail="Structural ratio ambiguity; not individually identifiable").to_dict(),
                  SurrogateGateResult("physical_experiment_validation",None,
                                      detail="Synthetic numerical reference, no experimental measurements").to_dict()])
    artifact=out/"inference.npz"
    np.savez_compressed(artifact,**artifacts)
    report={"seed":SEED,"groups":{k:v.tolist() for k,v in GROUPS.items()},"metrics":metrics,"reference":ref,
            "max_native_energy_residual":float(data["balance"].max()),"gates":gates,
            "decision":"REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
            "scope":"Civil low-temperature 1D cylinder. No full 3D flow, experimental or rating validation.",
            "sha256":{"data":digest(data_path),"inference":digest(artifact)}}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,3,figsize=(12,4))
    i=16
    ax[0].plot(data["nodes_m"][i]*1000,data["field"][i],label="native FV")
    for mode in MODES:
        ax[0].plot(HOLD*data["geometry"][i,1]*1000,artifacts[mode+"_pred"][i,:5],".",label=mode)
    ax[0].set(title="Held-out civil fin profile",xlabel="Axial position (mm)",ylabel="Temperature (°C)")
    ax[0].legend(fontsize=7)
    truth=np.exp(data["theta"][GROUPS["locked"]])
    ax[1].scatter(truth[:,0],truth[:,1],marker="x",label="synthetic truth")
    for mode in MODES:
        fit=np.exp(artifacts[mode+"_log_parameters"][GROUPS["locked"]])
        ax[1].scatter(fit[:,0],fit[:,1],label=mode)
    ax[1].set(title="Independent locked inference",xlabel="h (W/m²K)",ylabel="k (W/mK)")
    ax[1].legend(fontsize=7)
    m=ref["mesh"]
    ax[2].loglog([a["cells"] for a in m],[a["temp_rmse"] for a in m],".-",label="Temperature RMSE (K)")
    ax[2].loglog([a["cells"] for a in m],[a["flux_relative"] for a in m],".-",label="Flux relative error")
    ax[2].set(title="Independent FV refinement",xlabel="Axial cells")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/"inference.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
