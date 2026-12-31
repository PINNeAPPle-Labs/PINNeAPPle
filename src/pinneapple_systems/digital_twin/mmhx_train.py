"""Offline operator benchmark. Run with python -m pinneapple_systems.digital_twin.mmhx_train DIR."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .mmhx import cell
from .mmhx_cht import study


def dataset():
    x, y, cases, held = [], [], [], []
    for width in (1, 2, 3):
        for length, offset in [(6,2), (6,4), (6,6), (6,8), (8,4), (8,6), (8,8), (10,6)]:
            flow = cell(width, strip=length, offset=offset)
            mask = np.asarray(flow["solid"])[1:-1]
            for k in (16, 320):
                result = study(width, strip=length, offset=offset, conductivity=k)
                x.append(np.stack([mask, mask*k/320]))
                y.append(1-result["theta"])
                cases.append([width, length, offset, k])
                held.append(length == 10)
    return torch.tensor(np.array(x), dtype=torch.float32), torch.tensor(
        np.array(y), dtype=torch.float32), cases, torch.tensor(held)


def coords():
    return torch.stack(torch.meshgrid(*(torch.linspace(-1, 1, n) for n in (6, 12, 24)), indexing="ij"))


class DeepONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(576, 64), nn.GELU(), nn.Linear(64, 24))
        self.trunk = nn.Sequential(nn.Linear(3, 48), nn.Tanh(), nn.Linear(48, 24))
        self.register_buffer("points", coords().flatten(1).T)

    def forward(self, x):
        branch = self.branch(x[:, :, 0].flatten(1))
        return (branch @ self.trunk(self.points).T).reshape(-1, 6, 12, 24)


class FourierBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(8, 8, 3, 5, 5, dtype=torch.cfloat)*.05)
        self.local = nn.Conv3d(8, 8, 1)

    def forward(self, x):
        spectrum = torch.fft.rfftn(x, dim=(-3,-2,-1))
        low = torch.fft.fftshift(spectrum, dim=(-3,-2))
        out = torch.zeros_like(low)
        out[:, :, 2:5, 4:9, :5] = torch.einsum(
            "bijkm,iojkm->bojkm", low[:, :, 2:5, 4:9, :5], self.kernel)
        spatial = torch.fft.irfftn(torch.fft.ifftshift(out, dim=(-3,-2)), s=x.shape[-3:])
        return torch.nn.functional.gelu(self.local(x)+spatial)


class FNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("points", coords())
        self.net = nn.Sequential(nn.Conv3d(5, 8, 1), FourierBlock(), FourierBlock(),
                                 nn.Conv3d(8, 1, 1))

    def forward(self, x):
        return self.net(torch.cat([x,self.points.expand(len(x), -1,-1,-1,-1)], dim=1))[:, 0]


def train(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(332)
    x, y, cases, test = dataset()
    base = y[~test].mean(0)
    scale = (y[~test]-base).square().mean().sqrt()
    target = (y-base)/scale
    tests = [case for case, flag in zip(cases, test) if flag]
    report = dict(train=42, test=tests, metrics={})
    fields = dict(reference=y[test].numpy())
    for name, model in [("mean", None), ("DeepONet", DeepONet()), ("FNO", FNO())]:
        if model is None:
            pred = base.expand_as(y[test])
        else:
            opt = torch.optim.Adam(model.parameters(), lr=.005)
            for step in range(240):
                idx = torch.randperm(42)[:10]
                loss = (model(x[~test][idx])-target[~test][idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = base+scale*model(x[test])
            torch.save(dict(state=model.state_dict(), base=base, scale=scale), folder/(name+".pt"))
        diff = pred-y[test]
        fields[name] = pred.numpy()
        report["metrics"][name] = dict(
            relative_l2=float(diff.norm()/y[test].norm()), max_abs=float(diff.abs().max()),
            by_case=(diff.flatten(1).norm(dim=1)/y[test].flatten(1).norm(dim=1)).tolist())
        print(name, report["metrics"][name], flush=True)
    np.savez_compressed(folder/"fields.npz", **fields)
    (folder/"metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys
    from .mmhx_cht import refinement

    train(sys.argv[1])
    path = Path(sys.argv[1])
    data = json.loads((path/"metrics.json").read_text())
    data["mesh"] = refinement()
    (path/"benchmark.json").write_text(json.dumps(data, indent=2))
