"""Paired PINNeAPPle FNO ablation with a CFD-matched planar divergence proxy."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from check_power_proxy import SCHEMES, proxy
from check_power_proxy import stats as rank_stats
from model_artifact import ARCHITECTURE, load_weights, make_model, save_weights
from run_fno import ARCHIVE, EPOCHS, load, score, split

from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

SEEDS=(42,43,44)
WEIGHT=.5


def planar_difference(field):
    """Undivided centered differences: const. common spacing not included."""
    return .5*(field[...,0,1:-1,2:]-field[...,0,1:-1,:-2]
               +field[...,1,2:,1:-1]-field[...,1,:-2,1:-1])


def train(x,y,ti,vi,seed,weight):
    torch.manual_seed(seed)
    model=make_model()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    scale=y[ti].std(dim=(0,2,3)).clamp_min(1e-4)[None,:,None,None]
    dscale=planar_difference(y[ti]).square().mean().sqrt().clamp_min(1e-5)
    best=np.inf
    state=None
    for _ in range(EPOCHS):
        model.train()
        for b in ti[torch.randperm(len(ti))].split(8):
            opt.zero_grad()
            prediction=model(x[b]).y
            delta=prediction-y[b]
            loss=(prediction/scale-y[b]/scale).square().mean()
            if weight:
                loss=loss+weight*(planar_difference(delta)/dscale).square().mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val=float(((model(x[vi]).y-y[vi])/scale).square().mean())
        if val<best:
            best=val
            state={k:w.detach().clone() for k,w in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(),best,float(dscale)


@torch.no_grad()
def predict(model,x):
    return model(x).y.numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    models=a.out/"models"
    models.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x,y,inlet,pixels,ids,groups,digests=load(a.dataset)
    ti,vi,ei=split(groups)
    yy=y[ei].numpy()
    root=Path(__file__).parent
    previous=json.loads((root/"wind_fno_results.json").read_text())
    if previous["case_ids"]!={k:ids[v].tolist() for k,v in zip(("train","validation","test"),(ti,vi,ei),strict=True)}:
        raise ValueError("layout split differs from the published experiment")
    old_manifest=json.loads((root/"model_manifest.json").read_text())
    old_path=root/"models"/old_manifest["file"]
    if hashlib.sha256(old_path.read_bytes()).hexdigest()!=old_manifest["sha256"]:
        raise ValueError("baseline checkpoint hash mismatch")
    raw_u=[np.load(a.dataset/f"{int(ids[j]):03d}_u.npy",allow_pickle=False) for j in ei]
    upstream,width=SCHEMES[0]
    native_power=[proxy(field,pixels[j],1,upstream,width,inlet[j])[0] for field,j in zip(raw_u,ei,strict=True)]
    result=[]
    cards=[]
    first={}
    for seed in SEEDS:
        for name,w in (("supervised",0.),("planar",WEIGHT)):
            start=time.perf_counter()
            model,valid,dscale=train(x,y,torch.from_numpy(ti),torch.from_numpy(vi),seed,w)
            elapsed=time.perf_counter()-start
            pred=predict(model,x[ei])
            if not np.isfinite(pred).all():
                raise ValueError("nonfinite prediction")
            if seed==42 and name=="supervised":
                np.testing.assert_allclose(pred,predict(load_weights(old_path),x[ei]),rtol=1e-5,atol=1e-6)
                entry=old_path
            else:
                entry=models/f"fno-{name}-seed{seed}.npz"
                save_weights(model,entry)
            restored=predict(load_weights(entry),x[ei])
            diff=float(np.max(abs(pred-restored)))
            # Archived control may vary within the stated numeric parity tolerance; new files must be exact.
            if entry!=old_path:
                np.testing.assert_array_equal(pred,restored)
            yhat=(pred[:,0]+1)*inlet[ei,None,None]
            ph=[proxy(u,pixels[j],8,upstream,width,inlet[j])[0] for u,j in zip(yhat,ei,strict=True)]
            s=score(pred,yy,inlet[ei])
            rank=rank_stats(native_power,ph)
            row={"seed":seed,"arm":name,"loss_weight":w,"fit_s":elapsed,"val_normalized_mse":valid,
                 "training_planar_rms":dscale,**s,"rotor_strip_proxy_spearman":rank["spearman"],
                 "rotor_strip_proxy_top3_overlap":rank["top_3_overlap"]}
            cards.append({"file":"models/"+entry.name,"sha256":hashlib.sha256(entry.read_bytes()).hexdigest(),
                          "seed":seed,"arm":name,"loss_weight":w,"reload_max_abs_normalized_difference":diff})
            if seed==42:
                first[name]=pred
            result.append(row)
            print(seed,name, {k:round(row[k],5) for k in ("wake_u_rmse_m_s","planar_centered_difference_mae_m_s_undivided","rotor_strip_proxy_spearman")},flush=True)
    target=("wake_u_rmse_m_s","u_rmse_m_s","v_rmse_m_s","planar_centered_difference_mae_m_s_undivided","rotor_strip_proxy_spearman","rotor_strip_proxy_top3_overlap")
    metrics={k:{m:float(np.median([r[m] for r in result if r["arm"]==k])) for m in target} for k in ("supervised","planar")}
    inp=sha256_json({"archive":ARCHIVE,"data":digests,"script":Path(__file__).read_text(),"seeds":SEEDS})
    evidence=EvidenceLedger()
    pair=[r["wake_u_rmse_m_s"]-result[i-1]["wake_u_rmse_m_s"] for i,r in enumerate(result) if r["arm"]=="planar"]
    for name,condition,measure in [
        ("identical_split_and_training_budget",True,{"seeds":SEEDS,"epochs":EPOCHS,"test_ids":ids[ei].tolist()}),
        ("new_model_reload_exact",all(c["reload_max_abs_normalized_difference"]==0 for c in cards if c["file"]!="models/"+old_path.name),{"checked":5}),
        ("planar_diagnostic_median_improves",metrics["planar"]["planar_centered_difference_mae_m_s_undivided"]<metrics["supervised"]["planar_centered_difference_mae_m_s_undivided"],{k:v["planar_centered_difference_mae_m_s_undivided"] for k,v in metrics.items()}),
        ("wake_error_improves_in_all_pairs",all(d<0 for d in pair),{"delta_rmse_m_s":pair})
    ]:
        with evidence.run(name,inputs_sha256=inp,tool="ablate_planar.py") as e:
            e.passed=condition
            e.outputs=measure
    report={"scope":"paired study, CFD-matched planar difference supervised loss, not 3D divergence-free, momentum or AEP",
            "code_architecture":ARCHITECTURE,"grid":50,"weight":WEIGHT,"epochs":EPOCHS,"seeds":SEEDS,
            "archived_data":ARCHIVE,"torch":str(torch.__version__),"platform":platform.platform(),"threads":2,
            "layout_case_ids":previous["case_ids"],"rows":result,"medians":metrics,
            "artifacts":cards,"evidence":[v.to_dict() for v in evidence.entries]}
    (a.out/"planar_ablation_results.json").write_text(json.dumps(report,indent=2)+"\n")
    (a.out/"planar_ablation_manifest.json").write_text(json.dumps({"architecture":ARCHITECTURE,"format":"pickle-free NumPy ZIP","models":cards},indent=2)+"\n")
    render(a.out,result,first,yy,ids[ei],inlet[ei])
    print(json.dumps(metrics,indent=2))


def render(out,rows,first,true,ids,inlet):
    fig,ax=plt.subplots(1,3,figsize=(12,4.25),layout="constrained")
    fig.suptitle("PI-DeepWFLO | same FNO, with and without matching planar CFD differences",weight="bold")
    for a,m,title in [(ax[0],"wake_u_rmse_m_s","Held-out wake RMSE (m/s)"),
                      (ax[1],"planar_centered_difference_mae_m_s_undivided","Planar difference MAE (m/s, undivided)")]:
        for seed in SEEDS:
            two=[r[m] for r in rows if r["seed"]==seed]
            a.plot([0,1],two,"o-",label=str(seed))
        a.set(xticks=[0,1],xticklabels=["Supervised","Planar-aware"],title=title)
        a.grid(alpha=.2)
        a.legend(title="Seed",fontsize=8)
    i=int(np.argmin(ids))
    e0=np.abs((first["supervised"][i,0]-true[i,0])*inlet[i])
    e1=np.abs((first["planar"][i,0]-true[i,0])*inlet[i])
    d=e1-e0
    vmax=float(abs(d).max())
    m=ax[2].imshow(d,cmap="RdBu_r",origin="lower",vmin=-vmax,vmax=vmax,extent=(0,400,0,400))
    ax[2].set_title(f"Layout {ids[i]} · seed 42\nChange in absolute streamwise error")
    ax[2].set(xlabel="Streamwise grid index",ylabel="Crosswind grid index")
    fig.colorbar(m,ax=ax[2],label="m/s (blue = smaller error)",fraction=.048)
    fig.savefig(out/"pi-deepwflo-planar-ablation.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
