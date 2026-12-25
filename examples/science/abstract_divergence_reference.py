"""Execute only the abstract 3D mathematical quadrature reference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_science.abstract_divergence_reference import generate
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    d=generate()
    p=out/"quadrature.npz"
    if p.exists():
        raise FileExistsError("refuse overwrite")
    np.savez_compressed(p,**d)
    metrics={}
    gates=[]
    for key in ("volume_relative_error","surface_relative_error","theorem_residual"):
        v=d[key]
        minimum=float(np.log2(v[:,:-1]/v[:,1:]).min())
        metrics[key]={"mean":v.mean(0).tolist(),"max":v.max(0).tolist(),"min_order":minimum}
        gates.append(SurrogateGateResult(key+"_order",minimum>1.99,minimum,1.99,
                                         detail="lower bound").to_dict())
    gates.append(SurrogateGateResult("physical_validation",None,detail="Pure dimensionless mathematics").to_dict())
    report={"configurations":20,"levels":d["levels"].tolist(),"metrics":metrics,"gates":gates,
            "decision":"REVIEW" if all(g["passed"] is not False for g in gates) else "REJECT",
            "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
            "scope":"Pure dimensionless abstract vector calculus; no physical field or engineering interpretation."}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,2,figsize=(9,4))
    for key,v in metrics.items():
        ax[0].loglog(d["levels"],v["mean"],".-",label=key.replace("_"," "))
    ax[0].set(title="20 abstract domains",xlabel="Subdivisions per axis",ylabel="Relative error")
    ax[0].legend(fontsize=7)
    ax[1].scatter(d["exact"],d["volume"][:,-1],label="volume")
    ax[1].scatter(d["exact"],d["surface"][:,-1],marker="x",label="surface")
    ax[1].plot(d["exact"],d["exact"],".",label="independent exact")
    ax[1].set(title="Final quadrature comparison",xlabel="exact",ylabel="numerical")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out/"quadrature.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
