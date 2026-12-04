"""32-epoch CPU FNO baseline for public PI-DeepWFLO fields, not the paper network."""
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
from model_artifact import ARCHITECTURE, load_weights, make_model, save_weights
from scipy.ndimage import gaussian_filter

from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

GRID=50
SEED=42
EPOCHS=32
ARCHIVE="10.5281/zenodo.15809637"


def block_average(a):
    f=a.shape[-1]//GRID
    return a.reshape(GRID,f,GRID,f).mean((1,3))


def load(root):
    xs,ys,starts,ps,caseids,groups,digests=[],[],[],[],[],[],{}
    ids=[int(p.name.split("_")[0]) for p in sorted(root.glob("*_u.npy"))]
    if len(ids)!=128:
        raise ValueError(f"expected all 128 published cropped cases, found {len(ids)}")
    for i in ids:
        path=[root/f"{i:03d}_{s}.npy" for s in ("u","v","pixels","layout")]
        u,v,p,layout=(np.load(k,allow_pickle=False) for k in path)
        digests[i]=[hashlib.sha256(k.read_bytes()).hexdigest() for k in path]
        if u.shape!=(400,400) or v.shape!=(400,400) or p.shape!=layout.shape or p.shape[1]!=2:
            raise ValueError(f"invalid shapes in {i}")
        if not (np.isfinite(u).all() and np.isfinite(v).all() and np.isfinite(layout).all() and np.issubdtype(p.dtype,np.integer) and (p>=0).all() and (p<400).all()):
            raise ValueError(f"invalid samples in {i}")
        # Inlet boundary only (never the wake region): the '15.0' name is not the CFD inlet.
        inlet=float(u[:,0].mean())
        if inlet<=0 or np.ptp(u[:,0])>1e-6 or np.max(abs(v[:,0]))>1e-6:
            raise ValueError(f"unexpected left-boundary inlet profile in {i}")
        mask=np.zeros((GRID,GRID),dtype=np.float32)
        np.add.at(mask,(p[:,1]//8,p[:,0]//8),1.)
        mask=gaussian_filter(mask,.7)*4
        xs.append(np.stack((mask,np.full_like(mask,inlet/15.))))
        ys.append(np.stack((block_average(u/inlet-1),block_average(v/inlet))))
        groups.append(hashlib.sha256(np.array(sorted(map(tuple,p.tolist())),dtype="<i4").tobytes()).hexdigest())
        starts.append(inlet)
        caseids.append(i)
        ps.append(p)
    return (torch.tensor(np.array(xs),dtype=torch.float32),torch.tensor(np.array(ys),dtype=torch.float32),
            np.array(starts),ps,np.array(caseids),groups,digests)


def split(groups):
    # Group repeated layouts before splitting. Stable SHA ranking, independent of field values.
    ranked=sorted(set(groups),key=lambda s:hashlib.sha256(f"seed-42:{s}".encode()).hexdigest())
    n=len(ranked)
    train=set(ranked[:n*3//4])
    val=set(ranked[n*3//4:n*7//8])
    test=set(ranked[n*7//8:])
    return [np.where(np.isin(groups,list(s)))[0] for s in (train,val,test)]


def score(pred,true,inlet):
    e=(pred-true)*inlet[:,None,None,None]
    dimensional=true*inlet[:,None,None,None]
    wake=true[:,0]<-.1
    return {"u_rmse_m_s":float(np.sqrt((e[:,0]**2).mean())),
            "v_rmse_m_s":float(np.sqrt((e[:,1]**2).mean())),
            "u_r2":float(1-(e[:,0]**2).mean()/np.var((true[:,0]+1)*inlet[:,None,None])),
            "u_deficit_r2":float(1-(e[:,0]**2).mean()/np.var(dimensional[:,0])),
            "wake_u_rmse_m_s":float(np.sqrt((e[:,0][wake]**2).mean())),
            "wake_cells_fraction":float(wake.mean()),
            "planar_centered_difference_mae_m_s_undivided":float(np.sqrt(((e[:,0,1:-1,2:]-e[:,0,1:-1,:-2]+e[:,1,2:,1:-1]-e[:,1,:-2,1:-1])*.5)**2).mean())}


def train(x,y,parts):
    ti,vi,_=map(torch.as_tensor,parts)
    model=make_model()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    # Normalize targets with training statistics, preserving relative channel weight.
    scale=y[ti].std(dim=(0,2,3)).clamp_min(1e-4)[None,:,None,None]
    best=np.inf
    state=None
    for epoch in range(EPOCHS):
        model.train()
        for ids in ti[torch.randperm(len(ti))].split(8):
            opt.zero_grad()
            loss=(model(x[ids]).y/scale-y[ids]/scale).square().mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val=float(((model(x[vi]).y-y[vi])/scale).square().mean())
        if val<best:
            best=val
            state={k:w.detach().clone() for k,w in model.state_dict().items()}
        if (epoch+1)%8==0:
            print(f"epoch {epoch+1}: validation normalized loss={val:.5f}",flush=True)
    model.load_state_dict(state)
    return model.eval()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x,y,inlet,pixels,ids,groups,digests=load(a.dataset)
    parts=split(groups)
    ti,vi,ei=parts
    t0=time.perf_counter()
    mod=train(x,y,parts)
    fit_s=time.perf_counter()-t0
    t0=time.perf_counter()
    with torch.no_grad():
        pred=mod(x[ei]).y.numpy()
    infer_s=time.perf_counter()-t0
    model_path=a.out/"pinneapple-fno-seed42.npz"
    save_weights(mod,model_path)
    fresh=load_weights(model_path)
    with torch.no_grad():
        restored=fresh(x[ei]).y.numpy()
    np.testing.assert_array_equal(restored,pred)
    artifact={"architecture":ARCHITECTURE,"seed":SEED,"epochs":EPOCHS,"format":"NumPy ZIP state dict, no pickle",
              "num_parameters":sum(p.numel() for p in mod.parameters()),"sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "file":model_path.name,"reload_max_abs_difference":float(np.max(abs(restored-pred)))}
    (a.out/"model_manifest.json").write_text(json.dumps(artifact,indent=2)+"\n")
    true=y[ei].numpy()
    base=np.broadcast_to(y[ti].mean(0).numpy(),true.shape)
    zero=np.zeros_like(true)
    sc={"inlet_only":score(zero,true,inlet[ei]),"training_mean":score(base,true,inlet[ei]),"pinneapple_fno":score(pred,true,inlet[ei])}
    ledger=EvidenceLedger()
    key=sha256_json({"archive":ARCHIVE,"files":digests,"code":Path(__file__).read_text()})
    g=[{groups[i] for i in p} for p in parts]
    for name,passed,value in [
       ("layout_group_split",not (g[0]&g[1] or g[0]&g[2] or g[1]&g[2]),[len(g0) for g0 in g]),
       ("finite_prediction",bool(np.isfinite(pred).all()),bool(np.isfinite(pred).all())),
       ("beats_mean_on_wake_u_rmse",sc["pinneapple_fno"]["wake_u_rmse_m_s"]<sc["training_mean"]["wake_u_rmse_m_s"],sc["pinneapple_fno"]["wake_u_rmse_m_s"])
    ]:
        with ledger.run(name,inputs_sha256=key,tool="run_fno.py") as ent:
            ent.outputs={"value":value}
            ent.passed=passed
    j=int(np.argmin(ids[ei]))  # fixed visual choice independent of accuracy
    case=int(ids[ei[j]])
    report={"scope":"Independent FNO baseline, single seed, coarsened CFD planes and grouped split; not PI-DeepWFLO reproduction",
            "archive":ARCHIVE,"device":platform.platform(),"torch":str(torch.__version__),"threads":2,
            "grid":GRID,"epochs":EPOCHS,"fit_s":fit_s,"inference_s_test_batch":infer_s,"seed":SEED,
            "case_ids":{name:ids[k].tolist() for name,k in zip(("train","validation","test"),parts,strict=True)},
            "input_inflow_min_max_m_s":[float(inlet.min()),float(inlet.max())],
            "plotted_case":case,"scores":sc,"model_artifact":artifact,"evidence":[entry.to_dict() for entry in ledger.entries],
            "not_evaluated":["annual energy production","exact authors split","momentum residual","3D continuity","CFD runtime comparison"]}
    (a.out/"wind_fno_results.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(12,4.0),layout="constrained")
    fig.suptitle(f"PI-DeepWFLO public CFD · unseen layout {case} · streamwise velocity",weight="bold")
    t=(true[j,0]+1)*inlet[ei[j]]
    p0=(pred[j,0]+1)*inlet[ei[j]]
    lo,hi=min(t.min(),p0.min()),max(t.max(),p0.max())
    for ax,title,param,cmap,low,high in [
       (axes[0],"Authors’ CFD (block averaged)",t,"viridis",lo,hi),
       (axes[1],"PINNeAPPle FNO",p0,"viridis",lo,hi),
       (axes[2],"Absolute error",abs(p0-t),"magma",0,float(abs(p0-t).max())),
    ]:
        h=ax.imshow(param,origin="lower",extent=(0,400,0,400),cmap=cmap,vmin=low,vmax=high)
        w=pixels[ei[j]]
        ax.scatter(w[:,0],w[:,1],s=9,facecolors="none",edgecolors="white",linewidths=.55)
        ax.set(title=title,xlabel="Streamwise native grid index")
        fig.colorbar(h,ax=ax,label="m/s",fraction=.047)
    axes[0].set_ylabel("Crosswind native grid index")
    fig.savefig(a.out/"pi-deepwflo-fno-cfd-comparison.png",dpi=155)
    plt.close(fig)
    print(json.dumps(sc,indent=2))


if __name__=="__main__":
    main()
