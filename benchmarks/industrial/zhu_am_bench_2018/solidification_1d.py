"""Data-free similarity PINN for Zhu et al. §4.1 (not the 3D AM experiment)."""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import erf, erfc
from torch import nn

from pinneapple_neural.architectures.modified_mlp import ModifiedMLP
from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

K = (100., 211., 91.)
RHO = (2200., 2555., 2555.)
CP = (1700., 1190., 1190.)
LATENT = 398000.
COLD, HOT, MELT = 298.15, 973.15, 933.15
DT, SCALE = HOT - COLD, .01
UM = (MELT - COLD)/DT
B = tuple(SCALE*math.sqrt(r*c/k)/2 for r,c,k in zip(RHO,CP,K, strict=True))
JUMP = RHO[1]*LATENT*SCALE**2/(2*DT)
PAPER_COEFF = 7.095e-3
LIMIT = 8.
SOURCE = "10.1007/s00466-020-01952-9 §4.1, Table 1 and Eqs. 27–30"


def reference():
    """Independent sharp-interface similarity solution by scalar root finding."""
    g, s, liquid = B
    lead = K[0]*g/(K[1]*s)

    def contact(front):
        return UM/(1+lead*erf(s*front))

    def flux(front):
        u = contact(front)
        gs = K[1]*lead*u*(2*s/math.sqrt(math.pi))*math.exp(-(s*front)**2)
        gl = K[2]*(1-UM)*(2*liquid/math.sqrt(math.pi))*math.exp(-(liquid*front)**2)/erfc(liquid*front)
        return gs-gl-JUMP*front

    front = brentq(flux, .001, 3., xtol=1e-13)
    u = contact(front)

    def eval_field(eta):
        eta = np.asarray(eta)
        return np.where(eta < 0, u*(1+erf(g*eta)),
                        np.where(eta <= front,u*(1+lead*erf(s*eta)),
                                 1-(1-UM)*erfc(liquid*eta)/erfc(liquid*front)))
    return front, eval_field, flux(front)


def paper_temperature(eta):
    """Printed analytic formula; coefficients are rounded by the authors."""
    z = SCALE*np.asarray(eta)
    return np.where(z < 0,769.95+471.8*erf(96.69*z),
                    np.where(z <= PAPER_COEFF,769.95+360.2*erf(60.02*z),
                             973.15-111.4*erfc(91.39*z)))


class SimilarityPINN(nn.Module):
    """Three smooth fields with hard endpoint temperatures and an unknown front."""
    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleList(ModifiedMLP(1,1,hidden_dim=18,n_layers=3,n_fourier=6,sigma=.5)
                                    for _ in range(3))
        self.front_raw = nn.Parameter(torch.tensor(-1.1))
        self.contact_raw = nn.Parameter(torch.tensor(.1))

    def states(self):
        front = 0.02+2*torch.sigmoid(self.front_raw)
        contact = UM*torch.sigmoid(self.contact_raw)
        zero = torch.zeros_like(front)
        return ((zero-LIMIT,zero,zero,contact), (zero,front,contact,zero+UM),
                (front,zero+LIMIT,zero+UM,zero+1))

    def field(self, i, q, left, right):
        return (1-q)*left+q*right+q*(1-q)*self.fields[i](2*q-1).y

    def residual(self, i, q, state):
        left,right,lo,hi = state
        step = right-left
        u = self.field(i,q,lo,hi)
        dq = torch.autograd.grad(u.sum(),q,create_graph=True)[0]
        dqq = torch.autograd.grad(dq.sum(),q,create_graph=True)[0]
        eta = left+q*step
        return dqq/step.square()+2*B[i]**2*eta*dq/step

    def interface_fluxes(self, states):
        grads=[]
        for i, (a,b,lo,hi) in enumerate(states):
            q=torch.tensor([[0.],[1.]],requires_grad=True)
            u=self.field(i,q,lo,hi)
            grads.append(torch.autograd.grad(u.sum(),q,create_graph=True)[0].flatten()/(b-a))
        at_contact=(K[0]*grads[0][1]-K[1]*grads[1][0])/100
        at_front=(K[1]*grads[1][1]-K[2]*grads[2][0]-JUMP*states[1][1])/100
        return at_contact,at_front

    @torch.no_grad()
    def predict(self, eta):
        out=np.empty_like(eta)
        for i,(a,b,lo,hi) in enumerate(self.states()):
            m=(eta>=a.item()) & ((eta<=b.item()) if i==2 else (eta<b.item()))
            q=torch.from_numpy(((eta[m]-a.item())/(b-a).item())[:,None])
            out[m]=self.field(i,q,lo,hi).numpy().ravel()
        return COLD+DT*out


def train(seed):
    torch.manual_seed(seed)
    model=SimilarityPINN()
    q=(torch.arange(120)[:,None]+.5)/120

    def loss():
        t=q.detach().requires_grad_(True)
        states=model.states()
        bulk=sum(model.residual(i,t,state).square().mean() for i,state in enumerate(states))
        b=model.interface_fluxes(states)
        return bulk+4*sum(x.square() for x in b)

    adam=torch.optim.Adam(model.parameters(),lr=.005)
    for _ in range(800):
        adam.zero_grad()
        loss().backward()
        adam.step()
    lb=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=500,
                         tolerance_grad=1e-10,tolerance_change=1e-12,line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        value=loss()
        value.backward()
        return value

    lb.step(closure)
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref, truth, flux=reference()
    q=((torch.arange(503)[:,None]+.31)/503).requires_grad_(True)
    eta=np.linspace(-LIMIT,LIMIT,1501)
    yt=COLD+DT*truth(eta)
    yp=paper_temperature(eta)
    rows, curve=[],None
    for seed in (42,43,44):
        start=time.perf_counter()
        model=train(seed)
        train_s=time.perf_counter()-start
        pred=model.predict(eta)
        front=float(model.states()[1][1].detach())*SCALE
        e=pred-yt
        b=model.interface_fluxes(model.states())
        rms=[float(model.residual(i,q,s).detach().square().mean().sqrt()) for i,s in enumerate(model.states())]
        row={"seed":seed,"fit_seconds":train_s,"steps_adam":800,"lbfgs_max_iter":500,
             "front_coefficient_m_sqrt_s":front,"front_at_10s_mm":front*math.sqrt(10)*1000,
             "front_relative_error":abs(front-ref*SCALE)/(ref*SCALE),
             "temperature_rmse_k":float(np.sqrt(np.mean(e**2))),
             "temperature_max_ae_k":float(abs(e).max()),
             "heldout_pde_rms":rms,"contact_flux_mismatch_scaled":abs(float(b[0].detach())),
             "stefan_balance_mismatch_scaled":abs(float(b[1].detach()))}
        rows.append(row)
        if seed==42:
            curve=pred
    key=sha256_json({"config":SOURCE,"git_script_text":Path(__file__).read_text(),"seeds":[42,43,44]})
    ledger=EvidenceLedger()
    for label,limit,values in (
        ("front_error_against_independent_root",.02,[r["front_relative_error"] for r in rows]),
        ("temperature_rmse_against_independent_root_k",3.,[r["temperature_rmse_k"] for r in rows]),
        ("heldout_similarity_pde_rms",.03,[max(r["heldout_pde_rms"]) for r in rows]),
        ("contact_and_stefan_balance",.01,[max(r["contact_flux_mismatch_scaled"],r["stefan_balance_mismatch_scaled"]) for r in rows]),
    ):
        with ledger.run(label,inputs_sha256=key,tool="solidification_1d.py") as entry:
            entry.outputs={"atol":limit,"per_seed":values}
            entry.passed=max(values)<=limit
    report={"scope":"1D sharp-interface similarity PINN; no training labels; not 3D AMB2018-02",
            "doi":"10.1007/s00466-020-01952-9","cpu":next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),None) if Path("/proc/cpuinfo").exists() else platform.processor(),
            "torch":str(torch.__version__),"numpy":np.__version__,"threads":1,"data_labels":0,
            "reference_front_coefficient":ref*SCALE,"paper_front_coefficient":PAPER_COEFF,
            "reference_flux_residual":flux,"printed_paper_field_rmse_to_root_k":float(np.sqrt(np.mean((yp-yt)**2))),
            "runs":rows,"evidence":[x.to_dict() for x in ledger.entries]}
    (a.out/"solidification_1d_results.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),layout="constrained")
    fig.suptitle("Aluminum solidification in graphite | Zhu et al., §4.1",weight="bold")
    axes[0].plot(eta*SCALE*np.sqrt(10)*1000,yp,label="Published analytic",lw=2,color="#243a59")
    axes[0].plot(eta*SCALE*np.sqrt(10)*1000,curve,"--",label="PINNeAPPle, seed 42",lw=1.8,color="#d06522")
    axes[0].set(xlim=(-92,92),xlabel="Position at 10 s (mm)",ylabel="Temperature (K)")
    ts=np.linspace(5,10,101)
    axes[1].plot(ts,PAPER_COEFF*np.sqrt(ts)*1000,label="Published analytic",lw=2,color="#243a59")
    for r in rows:
        axes[1].plot(ts,r["front_coefficient_m_sqrt_s"]*np.sqrt(ts)*1000,"--",label=f"PINNeAPPle, seed {r['seed']}",lw=1.2)
    axes[1].set(xlabel="Time (s)",ylabel="Solid–liquid front (mm)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.savefig(a.out/"zhu-solidification-1d.png",dpi=155)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
