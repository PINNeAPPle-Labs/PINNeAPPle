"""Synthetic reference benchmark, not CFD or experimental validation."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from pinneapple_physics.potential.surrogate import MLP
from pinneapple_analysis.trust.trust_report import Check, TrustReport

def reference(x):
    return np.column_stack((1.1e-5*x**2,1.5e-7*x**2))
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="artifacts");p.add_argument("--steps",type=int,default=2000);a=p.parse_args()
    if a.steps<1: raise ValueError("steps must be positive")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);torch.manual_seed(42)
    train=rng.uniform(0,1000,2048);test=rng.uniform(0,1000,512)
    scale=np.array([11.,.15]); model=MLP(1,2,hidden=32,layers=3).double()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    x=torch.tensor(train[:,None]/1000,dtype=torch.float64);y=torch.tensor(reference(train)/scale,dtype=torch.float64)
    # Factor enforces zero thrust/torque at zero speed and nonnegative outputs.
    def predict(t): return t.square()*torch.nn.functional.softplus(model(t))
    for _ in range(a.steps):
        opt.zero_grad();loss=(predict(x)-y).square().mean();loss.backward();opt.step()
    with torch.no_grad():
        pred=predict(torch.tensor(test[:,None]/1000,dtype=torch.float64)).numpy()*scale
    err=float(np.sqrt(np.mean(((pred-reference(test))/scale)**2)))
    checks=[Check("synthetic held-out normalized RMSE","supports" if err<=.02 else "contradicts",critical=True,value=err,limit=.02),Check("experimental validation","not_run",reason="No measured data"),Check("CFD reference","not_run",reason="No CFD campaign")]
    report=TrustReport(checks,min_coverage=1.,model="drone rotor synthetic surrogate")
    np.savez(out/"rotor_dataset.npz",train_omega=train,train_y=reference(train),test_omega=test,test_y=reference(test),test_pred=pred)
    torch.save({"state_dict":model.state_dict(),"scale":scale.tolist(),"omega_max":1000.,"architecture":{"hidden":32,"layers":3}},out/"rotor.pt")
    (out/"trust.json").write_text(json.dumps(report.to_dict(),indent=2))
    (out/"model_card.json").write_text(json.dumps({"source":"synthetic quadratic law","inputs":"rad/s","outputs":["N","N m"],"valid_range":[0,1000],"normalized_rmse":err,"limitations":"No CFD, inflow, rotor interaction or experimental validation; analytic baseline is cheaper."},indent=2))
if __name__=="__main__":main()
