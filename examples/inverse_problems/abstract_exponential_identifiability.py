"""Abstract mathematical inverse study; no physical material or operational interpretation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_analysis.inverse_problems.abstract_exponential_identifiability import (
    COORDS,
    GROUPS,
    SEED,
    TIMES,
    generate,
    posterior,
    prior_from_train,
    response,
    study,
)
from pinneapple_systems.time_series.forecast_lab.double_well_reference import conformal_radius
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gate(name,value,threshold):
    return SurrogateGateResult(name,bool(value<=threshold),float(value),float(threshold)).to_dict()


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data_path=out/"data.npz"
    if data_path.exists():
        raise FileExistsError("refuse overwrite")
    data=generate()
    np.savez_compressed(data_path,**data)
    mean,cov=prior_from_train(data["theta"][GROUPS["train"]])
    ref=study()
    # Three resolutions at fixed training configuration only.
    quadrature={}
    for count in (1,2):
        gridfit=[posterior(data["observed"][0,:count],count,mean,cov,points=n) for n in (61,121,241)]
        quadrature[str(count)]={"means":[fit["mean"].tolist() for fit in gridfit],
                                "last_delta":float(np.linalg.norm(gridfit[-2]["mean"]-gridfit[-1]["mean"])),
                                "predictive_last_delta":float(np.max(np.abs(gridfit[-2]["pred"]-gridfit[-1]["pred"])))}
    ref["grid_quadrature"]=quadrature
    (out/"reference.json").write_text(json.dumps(ref,indent=2))
    metrics={}
    artifacts={"prior_mean":mean,"prior_cov":cov}
    gates=[gate("exact_one_coordinate_ridge",ref["ridge_pair_max_error"],1e-12),
           gate("one_coordinate_expected_rank_defect",ref["one_singular_values"][1],1e-12),
           gate("independent_ivp",ref["independent_ivp_max_error"],1e-9),
           gate("two_coordinate_nonzero_smallest_singular",max(0,1e-3-ref["two_singular_values"][1]),0),
           *[gate(f"training_grid_refinement_{k}",v["last_delta"],0.02) for k,v in quadrature.items()]]
    baseline=response(mean[None,None,:],COORDS[2:,None],TIMES[None,:])
    for ncoords in (1,2):
        label=f"{ncoords}_coordinate"
        fits=[posterior(o[:ncoords],ncoords,mean,cov) for o in data["observed"]]
        inferred=np.stack([p["mean"] for p in fits])
        postcov=np.stack([p["cov"] for p in fits])
        predicted=np.stack([p["pred"] for p in fits])
        psd=np.stack([p["pred_sd"] for p in fits])
        target=data["observed"][:,2:]
        # One scalar per independent dev configuration, conservative maximum standardized error.
        dev=GROUPS["dev"]
        dev_scores=(np.abs(predicted[dev]-target[dev])/psd[dev]).reshape(len(dev),-1).max(1)
        q=float(conformal_radius(np.zeros((len(dev),1)),dev_scores[:,None])[0])
        artifacts.update({f"{label}_theta_mean":inferred,f"{label}_theta_cov":postcov,
                          f"{label}_prediction":predicted,f"{label}_pred_sd":psd,f"{label}_dev_radius":q})
        metrics[label]={}
        for group,ids in GROUPS.items():
            rmse=float(np.sqrt(np.mean((predicted[ids]-target[ids])**2)))
            base_rmse=float(np.sqrt(np.mean((baseline-target[ids])**2)))
            coverage=float(np.mean(np.abs(predicted[ids]-target[ids])<=q*psd[ids]))
            simultaneous=float(np.mean(np.all(np.abs(predicted[ids]-target[ids])<=q*psd[ids],axis=(1,2))))
            metrics[label][group]={"prediction_rmse":rmse,"prior_mean_baseline_rmse":base_rmse,
                                   "parameter_rmse":np.sqrt(np.mean((inferred[ids]-data["theta"][ids])**2,axis=0)).tolist(),
                                   "mean_posterior_std":np.sqrt(np.diagonal(postcov[ids],axis1=1,axis2=2)).mean(0).tolist(),
                                   "coverage":coverage,"simultaneous_coverage":simultaneous,
                                   "mean_interval_radius":float(np.mean(q*psd[ids])),
                                   "dev_calibrated_multiplier":q}
        locked=metrics[label]["locked"]
        gates+=[gate(f"{label}_beats_prior_mean",locked["prediction_rmse"],locked["prior_mean_baseline_rmse"]),
                gate(f"{label}_coverage_shortfall",max(0,0.9-locked["coverage"]),0.05)]
    gates.append(SurrogateGateResult("physical_validation",None,detail="Abstract synthetic mathematics only").to_dict())
    gates.append(SurrogateGateResult("one_coordinate_separate_parameter_identification",None,
                                    detail="Structural rank one; prior-driven individual estimates").to_dict())
    artifact=out/"inference.npz"
    np.savez_compressed(artifact,**artifacts)
    report={"seed":SEED,"groups":{k:v.tolist() for k,v in GROUPS.items()},"metrics":metrics,"reference":ref,
            "gates":gates,"decision":"REJECT" if any(g["passed"] is False for g in gates) else "REVIEW",
            "scope":"Synthetic mathematical inference, not trained surrogate or calibrated physical model.",
            "coverage_note":"Only four independent dev configurations; empirical max-residual factor, no nominal guarantee.",
            "sha256":{"data":digest(data_path),"inference":digest(artifact)}}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,3,figsize=(12,4))
    i=16
    for k in range(4):
        ax[0].plot(TIMES,data["observed"][i,k],".-",label=f"coordinate {k}")
    ax[0].legend()
    ax[0].set(title="Synthetic abstract observations",xlabel="Dimensionless sample")
    for n in (1,2):
        label=f"{n}_coordinate"
        m=artifacts[f"{label}_theta_mean"][GROUPS["locked"]]
        ax[1].scatter(m[:,0],m[:,1],label=label)
    truth=data["theta"][GROUPS["locked"]]
    ax[1].scatter(truth[:,0],truth[:,1],marker="x",label="synthetic truth")
    ax[1].legend()
    ax[1].set(title="Locked coefficient inference",xlabel="abstract a",ylabel="abstract b")
    x=np.arange(2)
    vals=[metrics[f"{n}_coordinate"]["locked"]["prediction_rmse"] for n in (1,2)]
    bases=[metrics[f"{n}_coordinate"]["locked"]["prior_mean_baseline_rmse"] for n in (1,2)]
    ax[2].bar(x-.18,vals,.36,label="inference")
    ax[2].bar(x+.18,bases,.36,label="prior mean")
    ax[2].set_xticks(x,["one","two"])
    ax[2].set(title="Held-out observation RMSE",xlabel="Calibration coordinate count")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(out/"inference.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
