"""Methodological replication of Curl & Hu 2026 on the original held-out CFD fields."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pinneapple_neural.architectures.rom.pod import POD
from pinneapple_veriphysics.ledger import EvidenceLedger, sha256_json

DOI = "10.1016/j.aitf.2026.100040"
DATA_REVISION = "58911fc77390a70a6c71da0612e02b4976976283"
DEV_IDS = range(1, 101)
TEST_IDS = range(1601, 2001)
SEEDS = (42, 43, 44)


def load(root: Path, ids):
    meta = json.loads((root / "model_setup.json").read_text())
    cfg = meta["doe_configuration"]
    fields, files = [], {}
    coords = None
    for i in ids:
        f = root / f"sim_{i:04}.npz"
        files[i] = hashlib.sha256(f.read_bytes()).hexdigest()
        with np.load(f, allow_pickle=False) as d:
            t, xyz = d["yz-mid|temperature"], d["yz-mid|coordinates"]
            if t.shape != (11110,) or xyz.shape != (11110, 3):
                raise ValueError(f"unexpected shape in {f.name}")
            if not np.isfinite(t).all() or not np.isfinite(xyz).all():
                raise ValueError(f"non-finite data in {f.name}")
            if coords is None:
                coords = xyz
            elif not np.array_equal(xyz, coords):
                raise ValueError(f"node mismatch in {f.name}")
            fields.append(t)
    cols = [cfg[bc][p] for bc in sorted(cfg) for p in sorted(cfg[bc]) if isinstance(cfg[bc][p], list)]
    x = np.asarray(cols, dtype=np.float64).T[np.asarray(list(ids)) - 1]
    if x.shape != (len(ids), 6) or not np.isfinite(x).all():
        raise ValueError("unexpected DOE format")
    return x, np.asarray(fields, dtype=np.float64), coords, files


def metrics(y, pred):
    e = pred - y
    mse = np.mean(e**2)
    return {"mae_k": float(np.mean(np.abs(e))), "rmse_k": float(np.sqrt(mse)),
            "r2_flat": float(1 - mse / np.var(y)),
            "peak_mae_k": float(np.mean(np.abs(pred.max(1) - y.max(1))))}


def neural(x, z, seed):
    torch.manual_seed(seed)
    # Same width/dropout/batch protocol; PyTorch initialization/optimizer need not match Keras.
    net = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Dropout(.1),
                        nn.Linear(64, 64), nn.ReLU(), nn.Dropout(.1),
                        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
    tx, tz = map(lambda a: torch.tensor(a, dtype=torch.float32), (x, z))
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=.5, min_lr=1e-7)
    cut = 80
    best, state, stale = np.inf, None, 0

    def loss(pred, target):
        return (pred-target).square().mean() + .001*sum(net[i].weight.square().sum() for i in (0, 3, 6))

    for epoch in range(500):
        net.train()
        for ids in torch.randperm(cut).split(8):
            opt.zero_grad()
            loss(net(tx[ids]), tz[ids]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss(net(tx[cut:]), tz[cut:]))
        sch.step(val)
        if epoch >= 30:
            if val < best - 1e-7:
                best, state, stale = val, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
            if stale >= 80:
                break
    net.load_state_dict(state)
    return net.eval(), epoch + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="directory with model_setup.json and original sim_*.npz files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot-test-cases", type=int, choices=range(1, 400), metavar="N",
                   help="Evaluate only the first N held-out cases; not a reproduction.")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, nodes, dev_hashes = load(a.dataset, DEV_IDS)
    q, t, test_nodes, test_hashes = load(a.dataset, TEST_IDS if a.pilot_test_cases is None else range(1601, 1601 + a.pilot_test_cases))
    np.testing.assert_array_equal(nodes, test_nodes)
    start = time.perf_counter()
    # Match the released protocol: the basis and both scalers see all 100 development cases,
    # including the 20 cases used to monitor the NN. The final 400 never enter fitting.
    pod = POD(r=4).fit(torch.from_numpy(y))
    basis, mean = pod.basis_.numpy(), pod.mean_.numpy()

    def lift(coeff):
        return coeff @ basis.T + mean

    z = (y - mean) @ basis
    sx, sz = x.std(0), z.std(0)
    xx, qq = (x - x.mean(0))/sx, (q - x.mean(0))/sx
    zz = (z-z.mean(0))/sz
    pod_s = time.perf_counter() - start
    # Linear ridge on the same normalized features, POD rank, and development split.
    design = np.c_[np.ones(len(xx)), xx]
    penalty = np.diag([0., *([1e-3]*6)])
    ridge = np.linalg.solve(design.T@design + penalty, design.T@zz)
    ood = np.any((q < x.min(0)) | (q > x.max(0)), axis=1)
    results, predictions = [], []
    for seed in SEEDS:
        start = time.perf_counter()
        net, epochs = neural(xx, zz, seed)
        train_s = time.perf_counter() - start

        @torch.no_grad()
        def predict(points, net=net):
            return lift(net(torch.tensor(points, dtype=torch.float32)).numpy()*sz+z.mean(0))

        pred = predict(qq)
        predictions.append(pred)
        durations = []
        for _ in range(10):
            start = time.perf_counter()
            predict(qq)
            durations.append(time.perf_counter()-start)
        results.append({"seed": seed, "epochs": epochs, "fit_s": train_s,
                        "predict_test_batch_median_s": float(np.median(durations)), **metrics(t,pred),
                        "inside_box": metrics(t[~ood],pred[~ood]) if (~ood).any() else None,
                        "outside_box": metrics(t[ood],pred[ood]) if ood.any() else None})
    record = EvidenceLedger()
    ident = sha256_json({"revision":DATA_REVISION,"cases":dev_hashes|test_hashes,
                         "doe":hashlib.sha256((a.dataset/"model_setup.json").read_bytes()).hexdigest(),
                         "script":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    for check, passed, outputs in (
        ("split_integrity", not (set(dev_hashes) & set(test_hashes)), {"development":len(x),"test":len(q)}),
        ("temperature_sanity", all(np.isfinite(p).all() and p.min()>0 for p in predictions),
         {"min_prediction_k": min(float(p.min()) for p in predictions), "required":"finite and > 0 K"}),
        ("published_rmse_reference", results[0]["rmse_k"] <= 1.94,
         {"ours_k":results[0]["rmse_k"], "published_rounded_k":1.94,
          "note":"paper comparison, not an engineering acceptance threshold"}),
    ):
        if check == "published_rmse_reference" and a.pilot_test_cases is not None:
            continue
        with record.run(check, inputs_sha256=ident, tool="coldplate/run.py") as entry:
            entry.outputs, entry.passed = outputs, passed
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"doi": DOI, "dataset_revision": DATA_REVISION, "inputs_sha256": ident,
              "test_count":len(q), "pilot":a.pilot_test_cases is not None,
              "python":platform.python_version(), "platform":platform.platform(), "torch":str(torch.__version__),
              "numpy":np.__version__, "threads":1, "pod_s":pod_s,
              "pod_variance_fraction": float(pod.sv_.square().sum()/pod.total_energy_),
              "temperature_plane_nodes": t.shape[1], "outside_dev_box_count":int(ood.sum()),
              "pod_nn":results, "mean_field":metrics(t,np.broadcast_to(mean,t.shape)),
              "pod_ridge":metrics(t,lift((np.c_[np.ones(len(qq)),qq]@ridge)*sz+z.mean(0))),
              "pod_projection_floor":metrics(t,lift((t-mean)@basis)),
              "seed_spread_mean_k":float(np.std(predictions, axis=0).mean()),
              "ledger":[e.to_dict() for e in record.entries],
              "not_run":["3D momentum/energy balances","PDE residual","mesh convergence",
                         "calibrated predictive uncertainty","experimental validation"]}
    (a.out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "ledger"}, indent=2))


if __name__ == "__main__":
    main()
