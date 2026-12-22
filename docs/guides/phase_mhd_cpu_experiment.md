# PHASE residual diffusion CPU experiment

Scope: component test of the trajectory reader and upstream UNet, ElucidatedDiffusion
and Helmholtz projection. The conditioning field is persistence. No scOT, training
CLI, held-out CLI, turbulence or KH benchmark was exercised here.

On the periodic unit square take u=B and constant total pressure. Advection cancels
magnetic tension and the induction terms cancel. With Re=Rm=100 both fields solve
the heat equation. The chosen divergence-free mode has Laplacian eigenvalue
-8 pi^2, so its exact amplitude after one unit of time is exp(-8 pi^2/100).
The test set contains eight new translations of this same mode after 32 training
translations. This probes interpolation within one family only.

CPU run with Python 3.12, torch 2.16.0+cpu, NumPy 2.3.5, einops 0.8.2,
OMP_NUM_THREADS=2. Used individual upstream modules from
[PHASE](https://github.com/PHASE-MHD/PHASE) retrieved on 2026-12-22.
For replay use the installed phase package in a fresh working directory.
The original run imported the same modules under a local namespace.
Stochastic metrics may vary across environments.

| Diagnostic | Observed |
| --- | ---: |
| Mean EDM loss, first / last 100 updates | 0.177641 / 0.009344 |
| Global relative L2, persistence / corrected | 1.20245 / 0.13015 |
| Cases better than persistence | 8/8 |
| Spectral divergence RMS, u / B | 3.26e-7 / 3.00e-7 |
| Final total energy bias vs exact | +18.73% |
| RMS of u minus B | 0.03099 |

Projection maintained small divergence. The predicted field lost exact alignment
and dissipated too little energy. No production validation is implied.

## Replay

Run in an empty directory. The script writes exact.npy, small.pt and prediction.npy.

```python
import numpy as np
import torch
from phase.diffusion.models.elucidated_diffusion import UNet, ElucidatedDiffusion
from pinneapple_data.datasets.phase import trajectories

torch.manual_seed(42)
n = 9
x, y = np.mgrid[:n, :n] * (2*np.pi/n)
a, b = np.random.default_rng(42).uniform(0, 2*np.pi, (2, 40, 1, 1))
u = np.sin(x+a)*np.cos(y+b)
v = -np.cos(x+a)*np.sin(y+b)
initial = np.stack([u,v,u,v], -1)
# u=B, equal diffusivities 1/100, dt=1, constant total pressure
decay = np.exp(-8*np.pi**2/100)
np.save('exact.npy', np.stack([initial, initial*decay], 1).astype('f'))
data = torch.tensor(trajectories('exact.npy'))
ic, target = data.unbind(2)
net = UNet(dim=16, dim_mults=(1,), channels=4, self_condition=True,
           attn_heads=1, attn_dim_head=8, padding_mode='circular')
model = ElucidatedDiffusion(net, image_size=n, channels=4, helmholtz_projection=True,
                            sigma_max=2., S_churn=0, num_sample_steps=16)
opt = torch.optim.AdamW(model.parameters(), lr=0.002)
losses = []
for step in range(500):
    i = torch.randint(32,(8,))
    opt.zero_grad()
    loss = model(target[i]-ic[i], ic[i])
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if (step+1)%100 == 0:
        print(step+1, np.mean(losses[-100:]))
torch.save(model.state_dict(), 'small.pt')
model.eval()
with torch.no_grad():
    pred = ic[32:] + model.sample(ic[32:])
np.save('prediction.npy', pred.numpy())
import numpy as np
p = np.load('prediction.npy').astype(float)
i,t = np.load('exact.npy')[32:].transpose(1,0,4,2,3).astype(float)
k = 2*np.pi*np.fft.fftfreq(9,1/9)
def deriv(q,axis):
    return np.fft.ifft(np.fft.fft(q,axis=axis)*1j*(k[:,None] if axis==-2 else k),axis=axis).real
def rms(q):
    return np.mean(q*q)**.5
def div(q):
    return rms(deriv(q[:,0],-2)+deriv(q[:,1],-1))
print('baseline, L2, div u, div B, energy relative error, alignment rms, improved')
print(rms(i-t)/rms(t),rms(p-t)/rms(t),div(p),div(p[:,2:]),rms(p)**2/rms(t)**2-1,
      rms(p[:,:2]-p[:,2:]),sum(rms(a-c)<rms(b-c) for a,b,c in zip(p,i,t)))
```
