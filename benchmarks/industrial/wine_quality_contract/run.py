"""UCI 186 source and duplicate-aware academic regression audit, no PDE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pinneapple_data.datasets import load_dataset
from pinneapple_veriphysics.verify import Check, Report


def group_split(x, seed=194):
    # Group on actual float32 Arena features to prevent exact row leakage.
    _, groups = np.unique(x.astype(np.float32), axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    n = len(order)
    train, dev, locked = np.split(order, [int(0.7 * n), int(0.85 * n)])
    result = [np.flatnonzero(np.isin(groups, part)) for part in (train, dev, locked)]
    return groups, result


def metrics(y, p):
    error = p - y
    return {
        "mae": float(np.mean(abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2)),
    }


def audit(variant, archive, out):
    d = load_dataset("wine_quality", variant=variant, path=archive)
    x, y = d["X"], d["y"][:, 0]
    groups, (tr, dv, lk) = group_split(x)
    g_tr, g_dv, g_lk = (set(groups[ii]) for ii in (tr, dv, lk))
    overlap = len((g_tr & g_dv) | (g_tr & g_lk) | (g_dv & g_lk))
    if overlap:
        raise ValueError("Feature groups cross the declared split")
    # Exact legacy Arena row split: default config and seed; diagnostic only.
    idx = np.random.default_rng(42).permutation(len(x))
    ntr = min(1200, int(0.8 * len(x)))
    ev = idx[ntr : ntr + min(900, len(x) - ntr)]
    cross = np.isin(groups[ev], groups[idx[:ntr]])
    mean = x[tr].mean(0)
    scale = x[tr].std(0)
    if not np.all(scale > 0):
        raise ValueError("Constant train feature")
    ymean = float(y[tr].mean())
    z = (x[tr] - mean) / scale
    # fixed alpha=1, not selected using validation or locked labels.
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y[tr] - ymean))
    pred = (x - mean) / scale @ coef + ymean
    pred_mean = np.full(len(y), ymean)
    duplicate_count = len(x) - len(np.unique(groups))
    conflicts = sum(len(np.unique(y[groups == g])) > 1 for g in np.unique(groups))
    row = {
        "variant": variant,
        "source_sha256": d["source_sha256"],
        "rows": len(x),
        "features": x.shape[1],
        "groups": len(np.unique(groups)),
        "duplicate_feature_rows_beyond_first": int(duplicate_count),
        "conflicting_label_feature_groups": int(conflicts),
        "legacy_arena_train_rows": ntr,
        "legacy_arena_eval_rows": len(ev),
        "legacy_eval_rows_with_duplicate_train_features": int(cross.sum()),
        "legacy_eval_duplicate_fraction": float(cross.mean()),
        "split_counts": [len(tr), len(dv), len(lk)],
        "split_group_counts": [len(np.unique(groups[a])) for a in (tr, dv, lk)],
        "group_overlap_count": overlap,
        "target_counts": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(y, return_counts=True), strict=True)
        },
        "ridge_alpha": 1.0,
        "baseline": {
            name: metrics(y[ii], pred_mean[ii])
            for name, ii in zip(("dev", "locked"), (dv, lk), strict=True)
        },
        "ridge": {
            name: metrics(y[ii], pred[ii])
            for name, ii in zip(("dev", "locked"), (dv, lk), strict=True)
        },
    }
    np.savez_compressed(
        out / f"{variant}_audit.npz",
        X=x,
        y=y,
        groups=groups,
        train=tr,
        dev=dv,
        locked=lk,
        legacy_train=idx[:ntr],
        legacy_eval=ev,
        legacy_eval_duplicate=cross,
        predictions=pred,
        mean_predictions=pred_mean,
        feature_mean=mean,
        feature_scale=scale,
        target_mean=ymean,
        ridge_coefficients=coef,
    )
    return row


def run(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = [audit(v, archive, out) for v in ("red", "white")]
    checks = []
    for r in rows:
        for key, value, limit in (
            ("group_overlap", r["group_overlap_count"], 0),
            ("feature_count_difference", abs(r["features"] - 11), 0),
            (
                "legacy_duplicate_overlap",
                r["legacy_eval_rows_with_duplicate_train_features"],
                0,
            ),
            (
                "ridge_vs_mean_rmse",
                r["ridge"]["locked"]["rmse"] / r["baseline"]["locked"]["rmse"],
                1,
            ),
        ):
            checks.append(
                Check(
                    r["variant"] + "." + key,
                    "passed" if value <= limit else "failed",
                    value,
                    limit,
                )
            )
    checks.append(
        Check(
            "physical_validation",
            "not applicable",
            detail="Observational tabular labels, no physical equations.",
        )
    )
    checks.append(
        Check(
            "official_holdout",
            "not run",
            detail="No canonical split provided by UCI; new deterministic group split.",
        )
    )
    report = {
        "status": "REJECT" if any(c.status == "failed" for c in checks) else "REVIEW",
        "scope": "Data identity, leakage diagnostic and fixed statistical baselines; no physical qualification",
        "source": "Cortez et al. (2009), https://doi.org/10.24432/C56S3T, CC BY 4.0",
        "rows": rows,
        "verification": Report("evaluation", checks).to_dict(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    for a, r in zip(axes, rows, strict=True):
        a.bar(
            ["Mean", "Ridge"],
            [r["baseline"]["locked"]["rmse"], r["ridge"]["locked"]["rmse"]],
        )
        a.set(title=r["variant"] + " split", ylabel="Locked RMSE (label units)")
    fig.savefig(out / "baseline.png", dpi=150)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.archive, args.out)
