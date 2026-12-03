"""Export and reload all three published POD-NN seeds, without Python pickle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run import DEV_IDS, TEST_IDS, POD, SEEDS, load, metrics, neural


def architecture():
    return nn.Sequential(nn.Linear(6,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,64),nn.ReLU(),
                         nn.Dropout(.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4))


def load_model(path, seed):
    if seed not in SEEDS:
        raise ValueError("unexpected seed")
    with np.load(path,allow_pickle=False) as z:
        model=architecture().eval()
        state={k:torch.from_numpy(z[f"seed{seed}.{k}"].copy()) for k in model.state_dict()}
        model.load_state_dict(state,strict=True)
        transform={k:z[k].copy() for k in ("xmean","xs","zmean","zs","basis","mean")}
    return model,transform


@torch.no_grad()
def predict(model,tr,x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all():
        raise ValueError("expected finite N-by-6 SI operating conditions")
    y=model(torch.from_numpy(((x-tr["xmean"])/tr["xs"]).astype(np.float32))).numpy()
    return (y*tr["zs"]+tr["zmean"])@tr["basis"].T+tr["mean"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reference",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y,nodes,_=load(a.data,DEV_IDS)
    q,t,test_nodes,_=load(a.data,TEST_IDS)
    np.testing.assert_array_equal(nodes,test_nodes)
    pod=POD(r=4).fit(torch.from_numpy(y))
    basis,mean=pod.basis_.numpy(),pod.mean_.numpy()
    z=(y-mean)@basis
    tr={"basis":basis,"mean":mean,"xs":x.std(0),"xmean":x.mean(0),"zmean":z.mean(0),"zs":z.std(0)}
    arr=dict(tr)|{"yz_nodes_xyz_m":nodes}
    design=np.c_[np.ones(len(x)),(x-tr["xmean"])/tr["xs"]]
    penalty=np.diag([0., *([1e-3]*6)])
    arr["ridge_coefficients"]=np.linalg.solve(design.T@design+penalty,design.T@((z-tr["zmean"])/tr["zs"]))
    prior=json.loads(a.reference.read_text())
    dd=np.c_[np.ones(len(q)),(q-tr["xmean"])/tr["xs"]]
    ridge=((dd@arr["ridge_coefficients"])*tr["zs"]+tr["zmean"])@basis.T+mean
    for k,v in metrics(t,ridge).items():
        np.testing.assert_allclose(v,prior["pod_ridge"][k],rtol=1e-12,atol=1e-12)
    baseline={}
    for seed in SEEDS:
        model,_=neural((x-tr["xmean"])/tr["xs"],(z-tr["zmean"])/tr["zs"],seed)
        baseline[seed]=predict(model,tr,q)
        old=next(r for r in prior["pod_nn"] if r["seed"]==seed)
        got=metrics(t,baseline[seed])
        for k in ("rmse_k","mae_k","peak_mae_k"):
            np.testing.assert_allclose(got[k],old[k],rtol=1e-12,atol=1e-12)
        arr.update({f"seed{seed}.{k}":v.detach().numpy() for k,v in model.state_dict().items()})
    out=a.out/"pinneapple-coldplate-pod-nn.npz"
    np.savez_compressed(out,**arr)
    for seed in SEEDS:
        mod,tf=load_model(out,seed)
        np.testing.assert_array_equal(predict(mod,tf,q),baseline[seed])
    mm={"format":"pickle-free NumPy ZIP","seeds":list(SEEDS),
        "input_order_si":["chip1.thermal.heat_flux","chip2.thermal.heat_flux","inlet1.momentum.mass_flow_rate","inlet1.thermal.total_temperature","inlet2.momentum.mass_flow_rate","inlet2.thermal.total_temperature"],
        "architecture":[6,64,64,32,4],"output":"11110 yz-mid temperatures in K","fit_reexecuted":True,
        "full_test_cases":len(q),"reload_max_abs_diff_k":0.,"prior_metrics_match":True,
        "sha256":hashlib.sha256(out.read_bytes()).hexdigest()}
    (a.out/"model_manifest.json").write_text(json.dumps(mm,indent=2)+"\n")
    print(mm)


if __name__=="__main__":
    main()
