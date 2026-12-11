"""Compare aligned trajectories; never grant Verified automatically."""
import argparse,json
import numpy as np
from pipeline import load_case,FIELDS

def evaluate(reference,prediction):
    a,b=load_case(reference),load_case(prediction)
    for k in ("time","coordinates"):
        if a[k].shape!=b[k].shape or not np.allclose(a[k],b[k],rtol=0,atol=1e-12): raise ValueError("unaligned "+k)
    metrics={}
    absolute_errors={}
    for k in FIELDS:
        if a[k].shape!=b[k].shape: raise ValueError("shape mismatch "+k)
        norm=np.linalg.norm(a[k])
        error=float(np.linalg.norm(a[k]-b[k]))
        absolute_errors[k]=error
        metrics[k]=error/norm if norm>0 else (0.0 if error==0 else None)
    limits={"displacement":.05,"stress":.10,"absorbed_energy":.05}
    passed=all(metrics[k] is not None and metrics[k]<=v for k,v in limits.items())
    return {"relative_l2":metrics,"absolute_l2":absolute_errors,"field_gate_pass":passed,"status":"experimental","verified":False,
            "missing_gates":["experimental comparison","mesh/time convergence","energy balance","OOD","independent review"]}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("reference");p.add_argument("prediction");a=p.parse_args()
    print(json.dumps(evaluate(a.reference,a.prediction),indent=2))
