"""Numerical reference for pure dimensionless vector calculus."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pinneapple_science.abstract_circulation_reference import generate
from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    data=generate()
    path=out/"quadrature.npz"
    if path.exists():
        raise FileExistsError("refuse overwrite")
    np.savez_compressed(path,**data)
    e=data["relative_error"]
    orders=np.log2(e[:,:-1]/e[:,1:])
    max_green=float(data["green_error"].max())
    max_reverse=float(data["orientation_error"].max())
    gates=[SurrogateGateResult("polygon_green_identity",max_green<1e-11,max_green,1e-11).to_dict(),
           SurrogateGateResult("orientation_reversal",max_reverse<1e-11,max_reverse,1e-11).to_dict(),
           SurrogateGateResult("smooth_ellipse_second_order",bool(np.min(orders)>1.9),
                               float(np.min(orders)),1.9,detail="lower bound").to_dict(),
           SurrogateGateResult("physical_validation",None,detail="Abstract mathematics only").to_dict()]
    report={"configurations":len(e),"levels":data["levels"].tolist(),
            "mean_relative_errors":e.mean(0).tolist(),"max_relative_errors":e.max(0).tolist(),
            "min_observed_order":float(orders.min()),"max_green_error":max_green,
            "max_orientation_error":max_reverse,"gates":gates,
            "decision":"REVIEW" if all(g["passed"] is not False for g in gates) else "REJECT",
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "scope":"Pure abstract dimensionless mathematical quadrature; no device or electromagnetic claim."}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(1,2,figsize=(9,4))
    for n in (16,128):
        p=data[f"vertices_{n}"][0]
        ax[0].plot(*np.vstack([p,p[0]]).T,label=f"{n} segments")
    ax[0].set(aspect="equal",title="Abstract ellipse polygons")
    ax[0].legend()
    for row in e:
        ax[1].loglog(data["levels"],row,color="gray",alpha=.3)
    ax[1].loglog(data["levels"],e.mean(0),"o-",label="mean")
    ax[1].set(title="20 mathematical configurations",xlabel="Segments",ylabel="Relative integration error")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out/"quadrature.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
