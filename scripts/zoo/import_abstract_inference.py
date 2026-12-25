"""Add an exact archived pure mathematical inverse dataset and inference artifact.

The 121×121 normalized posterior is inference, not a pretrained neural model.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.special import logsumexp

NAME = "campaign_abstract_exponential_inference_data"
SOURCE = "e382b1e569ff2a8741426279fe8e219ce876c5c0"
FINAL = "3fbed665d095928687fb235d89930a629fa7f5e2"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3959"
DATA_SHA = "9a557b9d22f6c4a16ccd190b80b4d3e65f90dbaaf3fe496e6e3d473b5108b7e4"
INF_SHA = "3469dc84562075e118e61f757fb44c650f8273083f9a8ec33e29c2d2e6b15f1c"


def response(theta, coord, t):
    a, b = np.moveaxis(np.asarray(theta), -1, 0)
    return -np.expm1(-np.exp(a - b * coord) * t)


def verify(data, inf, report):
    """Recompute the abstract original grid posterior and summary metrics."""
    assert data["theta"].shape == (20, 2) and data["observed"].shape == data["clean"].shape == (
        20,
        4,
        5,
    )
    t, c, noise = data["times"], data["coordinates"], float(data["noise"])
    pm = data["theta"][:12].mean(0)
    pc = np.cov(data["theta"][:12], rowvar=False) + 0.04 * np.eye(2)
    np.testing.assert_array_equal(pm, inf["prior_mean"])
    np.testing.assert_array_equal(pc, inf["prior_cov"])
    a, b = np.meshgrid(np.linspace(-1, 1, 121), np.linspace(0, 1.5, 121), indexing="ij")
    grid = np.stack([a.ravel(), b.ravel()], axis=-1)
    delta = grid - pm
    prior = -0.5 * np.einsum("ni,ij,nj->n", delta, np.linalg.inv(pc), delta)
    target = data["observed"][:, 2:]
    base = response(pm[None, None, :], c[2:, None], t[None, :])
    future = response(grid[:, None, None, :], c[None, 2:, None], t[None, None, :])
    for n in (1, 2):
        label = f"{n}_coordinate"
        fitted = []
        pred = response(grid[:, None, None, :], c[None, :n, None], t[None, None, :])
        for obs in data["observed"][:, :n]:
            logw = prior - 0.5 * np.sum(((pred - obs) / noise) ** 2, axis=(1, 2))
            w = np.exp(logw - logsumexp(logw))
            assert np.isclose(w.sum(), 1)
            mu = w @ grid
            dx = grid - mu
            cov = (dx * w[:, None]).T @ dx
            fm = np.einsum("n,nij->ij", w, future)
            sd = np.sqrt(np.einsum("n,nij->ij", w, (future - fm) ** 2) + noise**2)
            fitted.append((mu, cov, fm, sd))
        m, cov, p, sd = [np.stack(v) for v in zip(*fitted, strict=True)]
        for k, v in (("theta_mean", m), ("theta_cov", cov), ("prediction", p), ("pred_sd", sd)):
            np.testing.assert_allclose(v, inf[f"{label}_{k}"], rtol=1e-12, atol=1e-13)
        abs_error = np.abs(p - target)
        scores = (abs_error[12:16] / sd[12:16]).reshape(4, -1).max(1)
        q = float(np.max(scores))
        np.testing.assert_allclose(q, inf[f"{label}_dev_radius"], rtol=1e-12)
        for role, ids in (("train", range(12)), ("dev", range(12, 16)), ("locked", range(16, 20))):
            ids = list(ids)
            assert data[role].tolist() == ids
            wanted = report["metrics"][label][role]
            actual = {
                "prediction_rmse": float(np.sqrt(np.mean((p[ids] - target[ids]) ** 2))),
                "prior_mean_baseline_rmse": float(np.sqrt(np.mean((base - target[ids]) ** 2))),
                "parameter_rmse": np.sqrt(np.mean((m[ids] - data["theta"][ids]) ** 2, axis=0)),
                "mean_posterior_std": np.sqrt(np.diagonal(cov[ids], axis1=1, axis2=2)).mean(0),
                "coverage": float(np.mean(abs_error[ids] <= q * sd[ids])),
                "simultaneous_coverage": float(
                    np.mean(np.all(abs_error[ids] <= q * sd[ids], axis=(1, 2)))
                ),
                "mean_interval_radius": float(np.mean(q * sd[ids])),
                "dev_calibrated_multiplier": q,
            }
            for k, v in actual.items():
                np.testing.assert_allclose(v, wanted[k], rtol=1e-10, atol=1e-12)
    return True


def stage(compact, output):
    src = read_zip(compact)
    assert sha(src["data.npz"]) == DATA_SHA and sha(src["inference.npz"]) == INF_SHA
    report = json.loads(src["report.json"])
    assert report["decision"] == "REVIEW"
    d, inf = arrays(src["data.npz"]), arrays(src["inference.npz"])
    verify(d, inf, report)
    assert all(not any(t in b for t in BAD) for b in src.values())
    target = output / "assets/datasets" / NAME
    target.mkdir(parents=True, exist_ok=False)
    normal = {}
    splits = {}
    for role in ("train", "dev", "locked"):
        ids = d[role]
        cols = {
            "configuration_id": ids,
            "theta_truth": d["theta"][ids],
            "clean_response": d["clean"][ids],
            "observed_response": d["observed"][ids],
            "coordinates": np.broadcast_to(d["coordinates"], (len(ids), 4)),
            "sample_times": np.broadcast_to(d["times"], (len(ids), 5)),
        }
        for n in (1, 2):
            for k in ("theta_mean", "theta_cov", "prediction", "pred_sd"):
                cols[f"{n}_coordinate_{k}"] = inf[f"{n}_coordinate_{k}"][ids]
            cols[f"{n}_coordinate_dev_radius"] = np.full(
                len(ids), inf[f"{n}_coordinate_dev_radius"]
            )
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original distinct synthetic mathematical configurations",
        }
    np.savez_compressed(target / "data.npz", **normal)
    (target / "inference.npz").write_bytes(src["inference.npz"])
    with zipfile.ZipFile(target / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for k, b in src.items():
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        target / "evidence.json",
        {
            "schema": "pinneapple.mathematical_inverse_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
            "original_data_sha256": DATA_SHA,
            "original_inference_sha256": INF_SHA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
            "geometry": None,
            "trained_neural_model": False,
        },
    )
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Abstract dimensionless exponential identifiability, posterior inference archive",
        "description": "20 original mathematical configurations and actual 121×121 normalized posterior inference; not a pretrained model.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; grid inference and empirical summaries reproduced; rank defect, no physical qualification.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematics", "inference"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original independent synthetic configuration groups (12/4/4); two prediction coordinates withheld from calibration.",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original synthetic reference or archived posterior summary",
            }
            for k in cols
        },
        "publication_blockers": [],
        "inference_artifact": "inference.npz",
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in target.iterdir()
        },
    }
    manifest = output / "manifest.fragment.json"
    fragment = json.loads(manifest.read_text())
    fragment["datasets"][NAME] = entry
    dump(manifest, fragment)
    print(
        NAME, DATA_SHA, INF_SHA, "all 40 posterior arrays and 6 group summaries exact", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("stage", type=Path)
    a = p.parse_args()
    stage(a.compact, a.stage)
