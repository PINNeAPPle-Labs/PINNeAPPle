"""Stage exact original civilian low-temperature bench cooling posterior research."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.special import logsumexp

NAME = "campaign_cooling_ratio_inference_data"
SOURCE = "c8aba6d5f131bc10258189077bf987bed717cbd7"
FINAL = "f4dedeff16345e2f1626c36c988fafcae71fe098"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3960"
DATA_SHA = "2e3e0867420ea1625464711ddcf0c9d0cb2d3484f90dc42824992f9af8c3d5fd"
INF_SHA = "49bc212c63d619acc475f55f9722c854200f2c00170733cd6cdf17f9a1cb35e0"


def verify(d, p, r):
    """Recompute original grid likelihood, all seeded draws and calibration summaries."""
    assert d["theta"].shape == (20, 4) and d["observed"].shape == d["truth"].shape == (20, 39)
    assert p["weights"].shape == (20, 401) and p["forecast"].shape == (20, 2048, 8)
    area, sigma = float(d["area"]), float(d["sensor_std"])
    assert area == 0.012 and sigma == 0.3
    early, future = d["time"][:31], d["time"][31:]
    h, c, t0, air = d["theta"][:12].T
    q = np.c_[np.log(h * area / c), t0, air, np.log(c)]
    center = q.mean(0)
    scale = np.maximum(2 * q.std(0, ddof=1), [0.3, 5.0, 2.0, 0.25])
    np.testing.assert_array_equal(center, p["prior_center"])
    np.testing.assert_array_equal(scale, p["prior_scale"])
    lr = p["rate_grid"]
    np.testing.assert_array_equal(lr, np.linspace(np.log(5e-5), np.log(0.002), 401))
    p0 = np.diag(1 / scale[1:3] ** 2)
    m0 = center[1:3]
    noisy = []
    for i, obs in enumerate(d["observed"][:, :31]):
        means, covs, logw = [], [], []
        for v in lr:
            e = np.exp(-np.exp(v) * early)
            x = np.c_[e, 1 - e]
            precision = p0 + x.T @ x / sigma**2
            cov = np.linalg.inv(precision)
            mean = cov @ (p0 @ m0 + x.T @ obs / sigma**2)
            lw = (
                0.5 * mean @ precision @ mean
                - 0.5 * np.linalg.slogdet(precision)[1]
                - 0.5 * ((v - center[0]) / scale[0]) ** 2
            )
            means.append(mean)
            covs.append(cov)
            logw.append(lw)
        weights = np.exp(np.asarray(logw) - logsumexp(logw))
        np.testing.assert_allclose(weights, p["weights"][i], rtol=1e-10, atol=1e-12)
        rng = np.random.default_rng(12118 + i)
        idx = rng.choice(len(lr), size=2048, p=weights)
        mu = np.asarray(means)[idx]
        chol = np.linalg.cholesky(np.asarray(covs)[idx])
        coeff = mu + np.einsum("nij,nj->ni", chol, rng.normal(size=(2048, 2)))
        rate = np.exp(lr[idx])
        cap = np.exp(rng.normal(center[3], scale[3], 2048))
        forecast = coeff[:, 1, None] + (coeff[:, 0, None] - coeff[:, 1, None]) * np.exp(
            -rate[:, None] * future
        )
        noisy.append(forecast + sigma * rng.normal(size=forecast.shape))
        for k, v in (
            ("rate", rate),
            ("coeff", coeff),
            ("C", cap),
            ("h_unknown", rate * cap / area),
            ("h_known", rate * d["theta"][i, 1] / area),
            ("forecast", forecast),
        ):
            np.testing.assert_allclose(v, p[k][i], rtol=1e-10, atol=1e-10)
    pred = p["forecast"].mean(1)
    np.testing.assert_allclose(pred, p["center_pred"], rtol=1e-12)
    lo, hi = np.quantile(noisy, [0.05, 0.95], axis=1)
    width = np.maximum(pred - lo, hi - pred)
    obs, truth = d["observed"][:, 31:], d["truth"][:, 31:]
    factor = max(
        1.0, float(np.quantile(abs(obs[12:16] - pred[12:16]) / width[12:16], 0.9, method="higher"))
    )
    np.testing.assert_allclose(factor, r["dev_calibration_factor"], rtol=1e-12)
    np.testing.assert_allclose(width * factor, p["calibrated_width"], rtol=1e-10, atol=1e-10)
    locked = np.arange(16, 20)
    cover = np.mean(abs(obs[locked] - pred[locked]) <= p["calibrated_width"][locked])
    np.testing.assert_allclose(cover, r["locked_noisy_coverage"])
    for i in locked:
        m = r["locked_metrics"][str(i)]
        rate = d["theta"][i, 0] * area / d["theta"][i, 1]
        actual = {
            "future_latent_rmse_C": np.sqrt(np.mean((pred[i] - truth[i]) ** 2)),
            "ls_future_latent_rmse_C": np.sqrt(np.mean((p["baseline"][i] - truth[i]) ** 2)),
            "rate_relative_error": abs(np.median(p["rate"][i]) - rate) / rate,
            "future_noisy_coverage": np.mean(abs(obs[i] - pred[i]) <= p["calibrated_width"][i]),
            "true_rate": rate,
        }
        for k, v in actual.items():
            np.testing.assert_allclose(v, m[k], rtol=1e-10, atol=1e-12)
    assert r["status"] == "REJECT" and cover == 0.9375
    return True


def stage(compact, native, output):
    src = read_zip(compact)
    raw = read_zip(native)["source.npz"]
    assert (
        raw == src["source.npz"] and sha(raw) == DATA_SHA and sha(src["posterior.npz"]) == INF_SHA
    )
    for k, digest in json.loads(src["sha256.json"]).items():
        assert sha(src[k]) == digest
    d, p = arrays(raw), arrays(src["posterior.npz"])
    r = json.loads(src["report.json"])
    verify(d, p, r)
    assert all(not any(t in b for t in BAD) for b in src.values())
    dest = output / "assets/datasets" / NAME
    dest.mkdir(parents=True, exist_ok=False)
    normal, splits = {}, {}
    for role, ids in (
        ("train", np.arange(12)),
        ("dev", np.arange(12, 16)),
        ("locked", np.arange(16, 20)),
    ):
        assert r["groups"][role] == ids.tolist()
        cols = {
            "configuration_id": ids,
            "heat_transfer_h": d["theta"][ids, 0],
            "heat_capacity_C": d["theta"][ids, 1],
            "initial_temperature": d["theta"][ids, 2],
            "ambient_temperature": d["theta"][ids, 3],
            "time": np.broadcast_to(d["time"], (len(ids), 39)),
            "latent_temperature": d["truth"][ids],
            "observed_temperature": d["observed"][ids],
            "posterior_future_mean": p["center_pred"][ids],
            "posterior_future_width": p["calibrated_width"][ids],
            "least_squares_baseline": p["baseline"][ids],
            "posterior_median_rate": np.median(p["rate"][ids], axis=1),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original disjoint synthetic civilian bench case groups",
        }
    np.savez_compressed(dest / "data.npz", **normal)
    (dest / "posterior.npz").write_bytes(src["posterior.npz"])
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for k, b in src.items():
            if k == "posterior.npz":
                continue
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.cooling_inverse_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
            "original_data_sha256": DATA_SHA,
            "original_inference_sha256": INF_SHA,
            "source_archives_sha256": [sha(compact.read_bytes()), sha(native.read_bytes())],
            "original_report_verdict": "REJECT",
            "publication_blockers": [],
            "geometry": None,
            "trained_neural_model": False,
            "inference_direct_file": "posterior.npz",
        },
    )
    units = {
        "heat_transfer_h": "W/(m^2*K)",
        "heat_capacity_C": "J/K",
        "initial_temperature": "degC",
        "ambient_temperature": "degC",
        "time": "s",
        "latent_temperature": "degC",
        "observed_temperature": "degC",
        "posterior_future_mean": "degC",
        "posterior_future_width": "K",
        "least_squares_baseline": "degC",
        "posterior_median_rate": "1/s",
    }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Low-temperature civil lumped cooling ratio identifiability, posterior archive",
        "description": "20 original synthetic bench cases with actual 401-point normalized posterior and 2048 draws; not a pretrained neural model.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT: individually unknown h/C structurally nonidentifiable; archived posterior and held-out rate/forecast summaries reproduced, no physical measurements.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil", "thermal", "inverse", "inference"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original independent synthetic configuration groups 12/4/4; eight future observations withheld from calibration.",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original synthetic source observation or archived posterior summary",
            }
            for k in cols
        },
        "publication_blockers": [],
        "inference_artifact": "posterior.npz",
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    dump(output / "manifest.fragment.json", {"models": {}, "datasets": {NAME: entry}})
    print(
        NAME,
        DATA_SHA,
        INF_SHA,
        "all original posterior/forecast draws, calibrated intervals and held-out summaries reverified",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.output)
