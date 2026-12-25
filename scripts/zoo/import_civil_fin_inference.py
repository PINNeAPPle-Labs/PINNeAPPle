"""Stage exact archived civil low-temperature fin mesh/inference dataset."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.linalg import solve_banded
from scipy.special import logsumexp

NAME = "campaign_civil_fin_inverse_data"
SOURCE = "2369bbf005d212d6962c1205ac07fbf9781938e2"
FINAL = "faf7056374220865b3383cf19fd8b8730ec0a47e"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3961"
DATA_SHA = "e572dba0e1f80627122b3312bf21c4b9a7fec5ae6911eecbd76d25fd840ef9a0"
INF_SHA = "5939f2bf3a65e7540eeb8de5ae6131e7d05ac682493a3bd46f733619530133be"
CAL = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
HOLD = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
MODES = ("h_known_k", "hk_temp", "hk_flux")


def analytic(h, k, d, length, tbase, tair, s):
    a = np.pi * d * d / 4
    p = np.pi * d
    m = np.sqrt(h * p / (k * a))
    beta = h / (m * k)
    denom = np.cosh(m * length) + beta * np.sinh(m * length)
    t = tair + (tbase - tair) * (np.cosh(m * length * (1 - s)) + beta * np.sinh(m * length * (1 - s))) / denom
    q = k * a * m * (tbase - tair) * (np.sinh(m * length) + beta * np.cosh(m * length)) / denom
    return t, q


def native(h, k, d, length, tbase, tair):
    n = 256
    dx = length / n
    a = np.pi * d * d / 4
    p = np.pi * d
    g = k * a / dx
    c = h * p * dx
    rhs = np.zeros(n)
    rhs[0] = g * (tbase - tair)
    ab = np.zeros((3, n))
    ab[0, 1:] = -g
    ab[2, :-1] = -g
    ab[1] = 2 * g + c
    ab[1, -1] = g + c / 2 + h * a
    theta = np.r_[tbase - tair, solve_banded((1, 1), ab, rhs)]
    q = g * (theta[0] - theta[1]) + c * theta[0] / 2
    side = c * (theta[0] / 2 + theta[1:-1].sum() + theta[-1] / 2)
    tip = h * a * theta[-1]
    return theta + tair, q, float(abs(q - side - tip) / max(abs(q), 1e-15))


def verify(d, inf, r):
    assert d["nodes_m"].shape == d["field"].shape == (20, 257)
    assert d["connectivity"].shape == (256, 2)
    np.testing.assert_array_equal(
        d["connectivity"], np.column_stack([np.arange(256), np.arange(1, 257)])
    )
    np.testing.assert_array_equal(d["nodes_m"], d["geometry"][:, 1, None] * d["coordinate"])
    for i, g in enumerate(d["geometry"]):
        t, q, b = native(*np.exp(d["theta"][i]), *g)
        np.testing.assert_allclose(t, d["field"][i], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(q, d["flux_true"][i], rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(b, d["balance"][i], rtol=1e-2, atol=1e-10)
    pm = d["theta"][:12].mean(0)
    pc = np.cov(d["theta"][:12], rowvar=False) + 0.03 * np.eye(2)
    np.testing.assert_array_equal(pm, inf["prior_mean"])
    np.testing.assert_array_equal(pc, inf["prior_cov"])
    target = np.column_stack([d["holdout"], d["flux_holdout"]])
    for mode in MODES:
        fits, baselines = [], []
        for i, g in enumerate(d["geometry"]):
            h0, k0 = np.exp(pm)
            if mode == "h_known_k":
                k0 = np.exp(d["theta"][i, 1])
                grid = np.column_stack(
                    [np.linspace(np.log(10), np.log(60), 121), np.full(121, np.log(k0))]
                )
            else:
                a, b = np.meshgrid(
                    np.linspace(np.log(10), np.log(60), 121),
                    np.linspace(np.log(8), np.log(40), 121),
                    indexing="ij",
                )
                grid = np.column_stack([a.ravel(), b.ravel()])
            delta = grid - pm
            logw = -0.5 * np.einsum("ni,ij,nj->n", delta, np.linalg.inv(pc), delta)
            h, k = np.exp(grid).T
            t, q = analytic(h[:, None], k[:, None], *g, CAL)
            logw -= 0.5 * np.sum(((t - d["calibration"][i]) / 0.5) ** 2, axis=1)
            q = q[:, 0]
            if mode == "hk_flux":
                logw -= 0.5 * ((q - d["flux_observed"][i]) / 0.012) ** 2
            w = np.exp(logw - logsumexp(logw))
            assert np.isclose(w.sum(), 1)
            estimate = w @ grid
            dx = grid - estimate
            cov = (dx * w[:, None]).T @ dx
            pred, _ = analytic(h[:, None], k[:, None], *g, HOLD)
            p = w @ pred
            sd = np.sqrt(w @ ((pred - p) ** 2) + 0.5**2)
            fq = w @ q
            fsd = np.sqrt(w @ ((q - fq) ** 2) + 0.012**2)
            fits.append((estimate, cov, np.r_[p, fq], np.r_[sd, fsd]))
            bt, bq = analytic(h0, k0, *g, HOLD)
            baselines.append(np.r_[bt, bq])
        estimate, cov, p, sd = [np.stack(a) for a in zip(*fits, strict=True)]
        base = np.asarray(baselines)
        for k, v in (("log_parameters", estimate), ("cov", cov), ("pred", p), ("sd", sd)):
            np.testing.assert_allclose(v, inf[f"{mode}_{k}"], rtol=1e-10, atol=1e-11)
        radius = float(np.max(np.abs(p[12:16] - target[12:16]) / sd[12:16]))
        np.testing.assert_allclose(radius, inf[f"{mode}_dev_multiplier"], rtol=1e-10)
        for role, ids in (
            ("train", list(range(12))),
            ("dev", list(range(12, 16))),
            ("locked", list(range(16, 20))),
        ):
            err = p[ids] - target[ids]
            berr = base[ids] - target[ids]
            coverage = np.abs(err) <= radius * sd[ids]
            actual = {
                "temperature_rmse_K": np.sqrt(np.mean(err[:, :5] ** 2)),
                "flux_rmse_W": np.sqrt(np.mean(err[:, 5] ** 2)),
                "baseline_temperature_rmse_K": np.sqrt(np.mean(berr[:, :5] ** 2)),
                "baseline_flux_rmse_W": np.sqrt(np.mean(berr[:, 5] ** 2)),
                "parameter_relative_rmse": np.sqrt(
                    np.mean((np.exp(estimate[ids] - d["theta"][ids]) - 1) ** 2, axis=0)
                ),
                "log_parameter_sd": np.sqrt(np.diagonal(cov[ids], axis1=1, axis2=2)).mean(0),
                "empirical_coverage": coverage.mean(),
                "simultaneous_coverage": np.all(coverage, axis=1).mean(),
                "mean_temperature_interval_radius_K": np.mean(radius * sd[ids, :5]),
                "mean_flux_interval_radius_W": np.mean(radius * sd[ids, 5]),
            }
            for k, v in actual.items():
                np.testing.assert_allclose(v, r["metrics"][mode][role][k], rtol=1e-9, atol=1e-11)
    assert r["decision"] == "REVIEW"
    return True


def stage(compact, output):
    src = read_zip(compact)
    assert sha(src["data.npz"]) == DATA_SHA and sha(src["inference.npz"]) == INF_SHA
    d, inf = arrays(src["data.npz"]), arrays(src["inference.npz"])
    r = json.loads(src["report.json"])
    assert r["sha256"] == {"data": DATA_SHA, "inference": INF_SHA}
    verify(d, inf, r)
    assert all(not any(t in v for t in BAD) for v in src.values())
    dest = output / "assets/datasets" / NAME
    dest.mkdir(parents=True, exist_ok=False)
    normal, splits = {}, {}
    for role in ("train", "dev", "locked"):
        ids = d[role]
        cols = {
            "configuration_id": ids,
            "log_h": d["theta"][ids, 0],
            "log_k": d["theta"][ids, 1],
            "diameter_m": d["geometry"][ids, 0],
            "length_m": d["geometry"][ids, 1],
            "base_temperature_C": d["geometry"][ids, 2],
            "ambient_temperature_C": d["geometry"][ids, 3],
            "nodes_m": d["nodes_m"][ids],
            "connectivity": np.broadcast_to(d["connectivity"], (len(ids), 256, 2)),
            "temperature_field_C": d["field"][ids],
            "calibration_temperature_C": d["calibration"][ids],
            "holdout_temperature_C": d["holdout"][ids],
            "flux_observed_W": d["flux_observed"][ids],
            "flux_holdout_W": d["flux_holdout"][ids],
            "flux_true_W": d["flux_true"][ids],
            "energy_residual": d["balance"][ids],
        }
        for mode in MODES:
            for k in ("log_parameters", "cov", "pred", "sd"):
                cols[f"{mode}_{k}"] = inf[f"{mode}_{k}"][ids]
            cols[f"{mode}_dev_multiplier"] = np.full(len(ids), inf[f"{mode}_dev_multiplier"])
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original separate synthetic civil fin geometries",
        }
    np.savez_compressed(dest / "data.npz", **normal)
    (dest / "inference.npz").write_bytes(src["inference.npz"])
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for k, b in src.items():
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_fin_inverse_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
            "original_data_sha256": DATA_SHA,
            "original_inference_sha256": INF_SHA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REVIEW",
            "geometry": "original 1D axial node coordinates and connectivity, circular analytical section; no 3D CAD",
            "publication_blockers": [],
            "trained_neural_model": False,
        },
    )
    unit = {
        "diameter_m": "m",
        "length_m": "m",
        "nodes_m": "m",
        "base_temperature_C": "degC",
        "ambient_temperature_C": "degC",
        "temperature_field_C": "degC",
        "calibration_temperature_C": "degC",
        "holdout_temperature_C": "degC",
        "flux_observed_W": "W",
        "flux_holdout_W": "W",
        "flux_true_W": "W",
    }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Civil low-temperature 1D fin inverse observability, native mesh and posterior archive",
        "description": "20 actual original nodal FV cylinder configurations, 257 nodes/256 cells each, three posterior modes and native fields; not neural training or 3D CAD.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; all native FV fields and 60 original posterior fits replayed, no physical experiment qualification; temperature-only ratio ambiguity.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "thermal", "civil", "inverse", "geometry"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original separate 12/4/4 synthetic fin geometry configurations.",
        "columns": {
            k: {
                "unit": unit.get(k, "1"),
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original native geometry/field/observation or posterior summary",
            }
            for k in cols
        },
        "publication_blockers": [],
        "inference_artifact": "inference.npz",
        "production_approved": False,
        "files": {
            p.name: {"sha256": sha(p.read_bytes()), "size": p.stat().st_size}
            for p in dest.iterdir()
        },
    }
    path = output / "manifest.fragment.json"
    fragment = json.loads(path.read_text())
    fragment["datasets"][NAME] = entry
    dump(path, fragment)
    print(
        NAME,
        DATA_SHA,
        INF_SHA,
        "20 native fields/meshes and all 60 posterior fits reverified",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("stage", type=Path)
    a = p.parse_args()
    stage(a.compact, a.stage)
