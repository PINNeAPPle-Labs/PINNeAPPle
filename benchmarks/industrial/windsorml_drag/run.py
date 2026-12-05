"""Scalar WindsorML benchmark: author WMLES coefficients, official v2 splits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from pinneapple_veriphysics.surrogate_gates import SurrogateGateResult, relative_l2

RELEASE = "ba7e66955650b2ff0482517f256d84c1eda815e7"
FILES = {
    "geo_parameters_all.csv": "c0b224cd872fab96c7100c3d3731ed5c5e9996aaef7792352995dbe63cf9edf8",
    "force_mom_all.csv": "521b290f3df7f38b3e475f83c330e7511dfdd288b8544b5711d225fe07cb0d9d",
    "manifest.json": "0dc6f1801a9a3e7ee5a26c5ac5c465333495f1455525db1cc2caefcbfd0cfb02",
}
FEATURES = ("ratio_length_back_fast", "ratio_height_nose_windshield", "ratio_height_fast_back",
            "side_taper", "clearance", "bottom_taper_angle", "frontal_area")
REGIMES = {"full": (276, 33, 35), "geometry": (239, 34, 71), "high_drag": (239, 35, 70)}
FAMILIES = ("mean", "ridge", "rbf")
EXCLUDED = {31, 134, 231, 242, 271, 305, *range(350, 355)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path, columns):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    entries = {int(row["run"]): [float(row[col]) for col in columns] for row in rows}
    if len(entries) != len(rows):
        raise ValueError("duplicate run ID in CSV")
    return entries


def split_data(root):
    for file, sha in FILES.items():
        if digest(root/file) != sha:
            raise ValueError(f"checksum mismatch: {file}")
    x = table(root/"geo_parameters_all.csv", FEATURES)
    y = table(root/"force_mom_all.csv", ("cd",))
    m = json.loads((root/"manifest.json").read_text())
    for regime, sizes in REGIMES.items():
        ids = [np.array([int(k.removeprefix("run_")) for k in m[regime+"_"+p]])
               for p in ("train", "val", "test")]
        joined = np.concatenate(ids)
        if tuple(map(len, ids)) != sizes or set(joined) != set(range(355))-EXCLUDED or len(set(joined)) != len(joined):
            raise ValueError(f"unexpected v2 split: {regime}")
        yield regime, [(i, np.array([x[k] for k in i]), np.array([y[k][0] for k in i])) for i in ids]


def predict(p, x):
    z = (x-p["center"])/p["scale"]
    family = str(p["family"])
    if family == "mean":
        return np.full(len(x), p["target_mean"])
    if family == "ridge":
        return p["target_mean"] + z @ p["weights"]
    if family == "rbf":
        return p["target_mean"] + np.exp(-p["gamma"]*cdist(z, p["centers"], "sqeuclidean")) @ p["weights"]
    raise ValueError(f"unknown family: {family}")


def fit(x, y, xv, yv, family):
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("nonfinite train input")
    scale = x.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("constant geometry feature")
    p = {"family": np.asarray(family), "center": x.mean(axis=0), "scale": scale,
         "target_mean": np.asarray(y.mean()), "features": np.asarray(FEATURES)}
    z = (x-p["center"])/scale
    target = y - y.mean()
    if family == "mean":
        return p
    if family == "ridge":
        candidates = ((a, 0.) for a in (1e-4, .01, .1, 1., 10.))
    else:
        candidates = ((a, g) for a in (1e-4, .001, .01, .1, 1.) for g in (.03, .1, .3, 1.))
    best = None
    for alpha, gamma in candidates:
        gram = z.T@z if family == "ridge" else np.exp(-gamma*cdist(z,z,"sqeuclidean"))
        rhs = z.T@target if family == "ridge" else target
        weights = np.linalg.solve(gram + alpha*np.eye(len(gram)), rhs)
        model = {**p, "weights": weights, "alpha": np.asarray(alpha), "gamma": np.asarray(gamma)}
        if family == "rbf":
            model["centers"] = z
        loss = np.mean((predict(model, xv)-yv)**2)
        if best is None or loss < best[0]:
            best = (loss, model)
    return best[1]


def score(pred, ref):
    err = pred-ref
    r = float(spearmanr(pred, ref).statistic) if np.ptp(pred)>0 else None
    l2 = relative_l2(pred, ref)
    checks = [SurrogateGateResult("nonnegative_drag", bool((pred>=0).all()), float(pred.min()), 0.),
              SurrogateGateResult("finite_predictions", bool(np.isfinite(pred).all())),
              SurrogateGateResult("benchmark_accuracy", l2<=.05, l2, .05,
                                  "Local 5% relative L2 target, not an author threshold."),
              SurrogateGateResult("flow_conservation", None, detail="Scalar output; no field available.")]
    return dict(rmse_cd=float(np.sqrt(np.mean(err**2))), mae_cd=float(np.mean(abs(err))),
                bias_cd=float(np.mean(err)), relative_l2=l2, spearman=r,
                max_abs_error_cd=float(np.max(abs(err))), gates=[i.to_dict() for i in checks])


def plot(out, panels):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.8), sharex=True, sharey=True, layout="constrained")
    for a, (k, y, p) in zip(ax, panels, strict=True):
        a.plot([.20,.52], [.20,.52], ls="--", color="#657389")
        a.scatter(y,p,s=18,alpha=.8,color="#0d806e")
        a.set(title=k.replace("_"," ").title(), xlabel="Author WMLES Cd")
        a.grid(alpha=.19)
    ax[0].set_ylabel("RBF model Cd")
    fig.suptitle("WindsorML: scalar drag on official v2 test splits")
    with plt.rc_context({"svg.hashsalt":"windsor-v2"}):
        fig.savefig(out/"comparison.svg", metadata={"Date":None})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csvout = []
    figs = []
    report = {}
    pack = {}
    inter = []
    for regime, ((tr,x,y), (va,xv,yv), (te,xt,yt)) in split_data(args.data):
        report[regime] = {"n": list(map(len, (tr,va,te))), "methods": {}}
        assert all(np.isfinite(d).all() for d in (x,y,xv,yv,xt,yt))
        for family in FAMILIES:
            model = fit(x,y,xv,yv,family)
            yp = predict(model,xt)
            prefix = regime+"__"+family+"__"
            pack.update({prefix+k:v for k,v in model.items()})
            inter.append((prefix, xt, yp))
            report[regime]["methods"][family] = score(yp,yt)
            report[regime]["methods"][family]["validation_rmse_cd"] = float(np.sqrt(np.mean((predict(model,xv)-yv)**2)))
            if family == "rbf":
                figs.append((regime,yt,yp))
                csvout += [(regime,int(i),float(a),float(b)) for i,a,b in zip(te,yt,yp,strict=True)]
    archive = args.out/"models.npz"
    np.savez_compressed(archive, **pack)
    with np.load(archive, allow_pickle=False) as saved:
        for pre,x,original in inter:
            check = predict({k[len(pre):]:saved[k] for k in saved.files if k.startswith(pre)}, x)
            np.testing.assert_array_equal(original, check)
    with (args.out/"predictions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("regime","run","reference_cd","rbf_cd"))
        w.writerows(csvout)
    (args.out/"metrics.json").write_text(json.dumps(
        {"source_revision":RELEASE,"artifact_sha256":digest(archive),"exact_reload_parity":True,
         "regimes":report},allow_nan=False,indent=2)+"\n")
    plot(args.out, figs)


if __name__ == "__main__":
    main()
