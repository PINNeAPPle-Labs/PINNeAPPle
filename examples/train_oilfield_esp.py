"""Train a CPU ESP vibration forecasting MLP on synthetic independent trajectories.
No real equipment calibration; predicts future vibration, not actual failure.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

def dataset(seed, count, window=12, horizon=6):
    rng=np.random.default_rng(seed)
    x=[]; y=[]
    for _ in range(count):
        t=np.arange(90)
        onset=rng.integers(20,60)
        v=rng.uniform(1,3)+rng.uniform(0,.15)*np.maximum(t-onset,0)+rng.normal(0,.15,len(t))
        for i in range(window,len(t)-horizon+1):
            x.append(v[i-window:i]); y.append(v[i+horizon-1])
    return torch.tensor(np.array(x),dtype=torch.float32),torch.tensor(y,dtype=torch.float32).unsqueeze(1)

def train(out, epochs=30, seed=42):
    if epochs<1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    x,y=dataset(seed,80); xt,yt=dataset(seed+1,20)
    mean=x.mean(); std=x.std().clamp_min(1e-6)
    model=nn.Sequential(nn.Linear(12,32),nn.Tanh(),nn.Linear(32,1))
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset((x-mean)/std,y),
        batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for a,b in loader:
            loss=nn.functional.mse_loss(model(a),b)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred=model((xt-mean)/std)
        mae=float((pred-yt).abs().mean())
        baseline=float((xt[:,-1:]-yt).abs().mean())
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"mean":mean,"std":std,"window":12,"horizon":6},out/"esp.pt")
    report={"test_mae_mm_s":mae,"persistence_mae_mm_s":baseline,"seed":seed,
        "train_trajectories":80,"test_trajectories":20,"data":"synthetic","validated_for_operations":False}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",default="runs/oilfield_esp")
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args(); print(train(a.out,a.epochs,a.seed))
