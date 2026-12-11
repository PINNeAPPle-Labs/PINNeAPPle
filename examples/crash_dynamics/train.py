"""Standalone graph surrogate baseline; fixed topology per trajectory, SI inputs.
Manifest JSON: list of {path, design_id, parameters, edges}; edges is a list of
directed [source,target] pairs. Outputs displacement only. No Verified claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pipeline import load_case

class GraphModel(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.encoder=nn.Linear(inputs,width)
        self.messages=nn.ModuleList([nn.Sequential(nn.Linear(2*width+3,width),nn.SiLU(),nn.Linear(width,width)) for _ in range(4)])
        self.decoder=nn.Linear(width,3)
    def forward(self,x,coords,edges):
        h=self.encoder(x); src,dst=edges
        for layer in self.messages:
            msg=layer(torch.cat((h[src],h[dst],coords[src]-coords[dst]),-1))
            agg=torch.zeros_like(h).index_add(0,dst,msg)
            count=torch.zeros(len(h),1,device=h.device).index_add(0,dst,torch.ones(len(dst),1,device=h.device))
            h=h+agg/count.clamp_min(1)
        return self.decoder(h)

def train(manifest,output,epochs=50,seed=42):
    torch.manual_seed(seed)
    rows=json.loads(Path(manifest).read_text())
    ids=sorted({r["design_id"] for r in rows})
    if len(ids)<5: raise ValueError("need at least five independent designs")
    np.random.default_rng(seed).shuffle(ids)
    n=max(1,len(ids)//5); test=set(ids[:n]); val=set(ids[n:2*n]); training=set(ids[2*n:])
    cases=[]
    for r in rows:
        d=load_case(r["path"]); p=np.asarray(r["parameters"],dtype=np.float32)
        c=d["coordinates"]; u=d["displacement"]
        if c.ndim!=2 or c.shape[1]!=3 or u.shape!=(len(d["time"]),len(c),3): raise ValueError("invalid displacement mesh")
        e=np.asarray(r["edges"],dtype=np.int64)
        if e.ndim!=2 or e.shape[1]!=2 or e.size==0 or e.min()<0 or e.max()>=len(c): raise ValueError("invalid edges")
        cases.append((r["design_id"],c,d["time"],p,u,e.T))
    fit=[c for c in cases if c[0] in training]
    def features(c,t,p):
        return np.column_stack((c,np.full(len(c),t),np.tile(p,(len(c),1))))
    X=np.concatenate([features(c,t,p) for _,c,ts,p,_,_ in fit for t in ts])
    mean=X.mean(0); scale=X.std(0); scale[scale==0]=1
    ys=max(float(np.sqrt(np.mean(np.concatenate([u.reshape(-1,3) for _,_,_,_,u,_ in fit])**2))),1e-12)
    model=GraphModel(len(mean)); opt=torch.optim.Adam(model.parameters(),lr=.001)
    def run(group,update):
        model.train(update); losses=[]
        with torch.set_grad_enabled(update):
            for ident,c,ts,p,u,e in cases:
                if ident not in group: continue
                coords=torch.tensor((c-mean[:3])/scale[:3],dtype=torch.float32)
                edges=torch.tensor(e,dtype=torch.long)
                for t,y in zip(ts,u):
                    x=torch.tensor((features(c,t,p)-mean)/scale,dtype=torch.float32)
                    loss=(model(x,coords,edges)-torch.tensor(y/ys,dtype=torch.float32)).square().mean()
                    if update: opt.zero_grad(); loss.backward(); opt.step()
                    losses.append(loss.item())
        return float(np.mean(losses))
    best=float("inf"); history=[]
    for epoch in range(epochs):
        tr=run(training,True); va=run(val,False); history.append([tr,va])
        if va<best:
            best=va; state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    torch.save({"state_dict":state,"inputs":len(mean),"mean":mean.tolist(),"scale":scale.tolist(),"output_scale":ys,"parameter_min":np.min([c[3] for c in fit],axis=0).tolist(),"parameter_max":np.max([c[3] for c in fit],axis=0).tolist()},out/"model.pt")
    (out/"metrics.json").write_text(json.dumps({"status":"experimental","seed":seed,"train":sorted(training),"validation":sorted(val),"test":sorted(test),"test_normalized_mse":run(test,False),"history":history},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest");p.add_argument("output");p.add_argument("--epochs",type=int,default=50);a=p.parse_args()
    if a.epochs<1: p.error("epochs must be positive")
    train(a.manifest,a.output,a.epochs)
