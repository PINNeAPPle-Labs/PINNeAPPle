"""Geometry-held-out MMHX thermal benchmark, v12. See main for reproduction."""
import json
from pathlib import Path

import numpy as np

from .mmhx import cell
from .mmhx_cht import study


def split(length, offset):
    if length == 10 and offset == 6:
        return "original"
    if length == 8 and offset in (5, 7):
        return "blind"
    if length == 6 and offset in (3, 9):
        return "validation"
    return "train"


def generate(path):
    cases, masks, targets, rejected = [], [], [], []
    for length in (6, 8, 10):
        for width in (1, 2, 3):
            for offset in range(1, 12):
                flow = cell(width, strip=length, offset=offset)
                if flow["change"] >= 1e-7:
                    rejected.append((width, length, offset, flow["change"]))
                    continue
                for k in (16, 320):
                    result = study(width, strip=length, offset=offset, conductivity=k)
                    if result["imbalance"] > 1e-7:
                        raise ArithmeticError("Energy imbalance")
                    cases.append((width, length, offset, k))
                    masks.append(np.asarray(flow["solid"])[1:-1])
                    targets.append(1-result["theta"])
            print(length, width, len(cases), flush=True)
    np.savez_compressed(path, cases=cases, masks=masks, targets=targets, rejected=rejected)


def metrics(pred, truth):
    err = (pred-truth).flatten(1)
    values = err.norm(dim=1)/truth.flatten(1).norm(dim=1)
    return dict(relative_l2=float(err.norm()/truth.norm()), worst=float(values.max()),
                by_case=values.tolist(), max_abs=float(err.abs().max()))


def features(cases):
    # Periodic shift and physical geometry. No solver fields are needed.
    width, length, offset, k = np.asarray(cases).T
    angle = offset*np.pi/6
    return np.column_stack([width-2, (length-8)/2, k/320,
                            np.cos(angle), np.sin(angle), np.cos(2*angle), np.sin(2*angle)])


def groups(cases, training):
    """Identify training-only baselines by width, length and material."""
    keys = np.asarray(cases)[:, [0, 1, 3]]
    return [np.where(training & (keys == key).all(axis=1))[0] for key in keys]


def train(path, folder):
    import torch
    from torch import nn
    from .mmhx_train import FNO

    torch.manual_seed(332)
    torch.set_num_threads(2)
    dataset = np.load(path)
    cases = dataset["cases"]
    part = np.array([split(l, o) for _, l, o, _ in cases])
    train_ids = np.flatnonzero(part == "train")
    valid = np.flatnonzero(part == "validation")
    y = torch.tensor(dataset["targets"], dtype=torch.float32)
    masks = torch.tensor(dataset["masks"], dtype=torch.float32)
    ids = groups(cases, part == "train")
    if any(len(g) < 3 for g in ids):
        raise ValueError("Insufficient training coverage")
    base = torch.stack([y[g].mean(0) for g in ids])
    scale = (y[train_ids]-base[train_ids]).square().mean().sqrt()
    target = (y-base)/scale
    # POD-DeepONet: the discrete trunk consists of training-only spatial modes.
    basis = torch.linalg.svd(target[train_ids].flatten(1), full_matrices=False).Vh[:32]
    branch = nn.Sequential(nn.Linear(7,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,32))
    geometry = torch.tensor(features(cases), dtype=torch.float32)
    fno = FNO()
    fno.net[0] = nn.Conv3d(11,8,1)
    inputs = torch.cat((masks[:, None], geometry[:, :, None, None, None].expand(-1,-1,6,12,24)),1)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    results = {"mean": base}
    history = {}
    for name, net, steps in [("DeepONet", branch, 1600), ("FNO", fno, 550)]:
        def forward(idx):
            if name == "DeepONet":
                return (net(geometry[idx]) @ basis).reshape(-1, 6, 12, 24)
            return net(inputs[idx])

        opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        best = float("inf")
        best_state = None
        for step in range(1, steps+1):
            idx = train_ids[torch.randperm(len(train_ids))[:16].numpy()]
            pred = forward(idx)
            # Encourage the maximum principle and symmetry about the mid-plane.
            field = base[idx]/scale+pred
            violation = torch.relu(-field).square()+torch.relu(field-1/scale).square()
            loss = (pred-target[idx]).square().mean()+.1*violation.mean()
            loss = loss + .05*(pred-pred.flip(1)).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
            if not step % 25:
                with torch.no_grad():
                    guess = forward(valid)
                    score = float((guess-target[valid]).square().mean())
                    if score < best:
                        best = score
                        history[name] = step
                        best_state = {k:v.clone() for k,v in net.state_dict().items()}
        net.load_state_dict(best_state)
        with torch.no_grad():
            residual = torch.cat([forward(idx) for idx in np.array_split(np.arange(len(y)), 14)])
            results[name] = base + scale*.5*(residual+residual.flip(1))
        torch.save(dict(state=best_state, scale=scale, basis=basis if name=="DeepONet" else None,
                        cases=torch.tensor(cases[train_ids]), base=base[train_ids]), folder/(name+".pt"))
        print(name, history[name], flush=True)

    report = dict(train=len(train_ids), rejected=dataset["rejected"].tolist(), selected_step=history)
    for label in ("validation", "original", "blind"):
        idx = np.flatnonzero(part == label)
        report[label] = dict(cases=cases[idx].tolist(), scores={
            key:metrics(value[idx], y[idx]) for key,value in results.items()})
        print(label, {key:round(v["relative_l2"],5) for key,v in report[label]["scores"].items()}, flush=True)
    report.update(test=report["original"]["cases"], metrics=report["original"]["scores"])
    np.savez_compressed(folder/"predictions.npz", cases=cases, part=part, reference=y.numpy(),
                        **{k:v.numpy() for k,v in results.items()})
    (folder/"metrics.json").write_text(json.dumps(report,indent=2))
    return report



def predict(folder, name, cases):
    """Predict 1-theta on the training lattice without running a solver."""
    import torch
    from torch import nn
    from .mmhx_train import FNO

    if name not in ("DeepONet", "FNO"):
        raise ValueError("Unknown operator")
    data = torch.load(Path(folder)/(name+".pt"), map_location="cpu", weights_only=True)
    means = {(w,l,k):b for (w,l,_,k),b in zip(data["cases"].tolist(),data["base"])}
    base, masks = [], []
    z,y,x = np.indices((6,12,24))
    for w,l,o,k in cases:
        if (w,l,k) not in means or o not in range(1,12):
            raise ValueError("Unsupported geometry or material")
        base.append(means[w,l,k])
        masks.append((x%12 < l) & ((y-x//12*o)%12 < w))
    geom = torch.tensor(features(cases),dtype=torch.float32)
    if name == "DeepONet":
        net = nn.Sequential(nn.Linear(7,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,32))
    else:
        net = FNO()
        net.net[0] = nn.Conv3d(11,8,1)
    net.load_state_dict(data["state"])
    net.eval()
    with torch.no_grad():
        if name == "DeepONet":
            r = (net(geom) @ data["basis"]).reshape(-1,6,12,24)
        else:
            mask = torch.tensor(np.asarray(masks),dtype=torch.float32)
            r = net(torch.cat((mask[:,None],geom[:,:,None,None,None].expand(-1,-1,6,12,24)),1))
        return (torch.stack(base)+data["scale"]*.5*(r+r.flip(1))).numpy()


if __name__ == "__main__":
    import sys
    from .mmhx_cht import refinement

    directory = Path(sys.argv[1])
    directory.mkdir(exist_ok=True, parents=True)
    path = directory/"cases.npz"
    generate(path)
    report = train(path, directory)
    report["mesh"] = refinement()
    (directory/"benchmark.json").write_text(json.dumps(report,indent=2))
