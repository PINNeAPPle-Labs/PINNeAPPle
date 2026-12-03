"""Export and reload all three 1D similarity PINN seeds, without Python pickle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from solidification_1d import LIMIT, SCALE, SimilarityPINN, train

SEEDS=(42,43,44)


def load_model(path,seed):
    if seed not in SEEDS:
        raise ValueError("unexpected seed")
    torch.set_default_dtype(torch.float64)
    model=SimilarityPINN()
    with np.load(path,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[f"seed{seed}.{k}"].copy()) for k in model.state_dict()},strict=True)
    return model.eval()


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("out",type=Path)
    q.add_argument("--reference",type=Path,required=True)
    a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    eta=np.linspace(-LIMIT,LIMIT,1501)
    original=json.loads(a.reference.read_text())
    unpacked, predictions={},{}
    for seed in SEEDS:
        m=train(seed)
        front=float(m.states()[1][1].detach())*SCALE
        old=next(r for r in original["runs"] if r["seed"]==seed)
        np.testing.assert_allclose(front,old["front_coefficient_m_sqrt_s"],atol=1e-10,rtol=1e-8)
        unpacked.update({f"seed{seed}.{k}":v.detach().numpy() for k,v in m.state_dict().items()})
        predictions[seed]=m.predict(eta)
    dest=a.out/"pinneapple-zhu-1d-seeds.npz"
    np.savez_compressed(dest,**unpacked)
    for seed in SEEDS:
        n=load_model(dest,seed)
        np.testing.assert_array_equal(n.predict(eta),predictions[seed])
    report={"format":"pickle-free NumPy ZIP","seeds":list(SEEDS),"input":"eta=x/(0.01 sqrt(t)), limited to [-8,8]",
            "output":"temperature in K, moving phase front via SCALE * front * sqrt(t)",
            "fit_reexecuted":True,"prior_front_match":True,"reload_max_abs_diff_k":0.,
            "sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}
    (a.out/"model_manifest_1d.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
