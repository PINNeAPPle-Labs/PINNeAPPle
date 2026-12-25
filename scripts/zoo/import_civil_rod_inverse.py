"""Verify and stage exact original paired civilian rod inverse numerical artifacts."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

NAME = "campaign_civil_rod_inverse_data"
SOURCE = "edfa6d161e14cfe75e3c9a6cf405cecb9d66bbf4"
FINAL = "ac51ed1a506046c659a6c84a6c6914fec414b327"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3963"
DATA_SHA = "93e340a57e09e1f9b4030ada7d3e0621dd98ee2190695dbca5e732e6de558d16"
INF_SHA = "a89f9cbccf0d88c9c48ac1afaacabb2847e5c94b9c685b12fb26fe680bd4d7d5"
MODES = ("h_field", "base_bc")
CAL = {"h_field": np.linspace(1 / 15, 1, 12), "base_bc": np.linspace(1 / 3, 1, 5)}
HOLD = {
    "h_field": np.array([1 / 6, 5 / 12, 2 / 3, 11 / 12]),
    "base_bc": np.array([5 / 12, 7 / 12, 3 / 4, 11 / 12]),
}
NOISE = {"h_field": 0.15, "base_bc": 0.3}


def transfer(h, k, d, segment):
    area = np.pi * d * d / 4
    m = np.sqrt(4 * h / (k * d))
    g = k * area * m
    c = np.cosh(m * segment)
    s = np.sinh(m * segment)
    return np.array([[c, -s / g], [-g * s, c]])


def analytic(h, k, d, length, tbase, tair, coords):
    h = np.asarray(h)
    area = np.pi * d * d / 4
    segment = length / len(h)
    mat = np.eye(2)
    for v in h:
        mat = transfer(v, k, d, segment) @ mat
    tip = h[-1] * area
    theta = tbase - tair
    q = (tip * mat[0, 0] - mat[1, 0]) * theta / (mat[1, 1] - tip * mat[0, 1])
    vals = []
    for s in coords:
        y = np.array([theta, q])
        zone = min(int(s * len(h)), len(h) - 1)
        for v in h[:zone]:
            y = transfer(v, k, d, segment) @ y
        y = transfer(h[zone], k, d, length * s - zone * segment) @ y
        vals.append(y[0] + tair)
    return np.asarray(vals), q


def native(h, k, d, length, tbase, tair):
    h = np.asarray(h)
    n = 256
    dx = length / n
    area = np.pi * d * d / 4
    perimeter = np.pi * d
    segment_h = np.repeat(h, n // len(h))
    loss = (
        perimeter
        * dx
        * np.r_[segment_h[0] / 2, (segment_h[:-1] + segment_h[1:]) / 2, segment_h[-1] / 2]
    )
    g = k * area / dx
    ab = np.zeros((3, n))
    ab[0, 1:] = -g
    ab[2, :-1] = -g
    ab[1] = 2 * g + loss[1:]
    ab[1, -1] = g + loss[-1] + h[-1] * area
    rhs = np.zeros(n)
    rhs[0] = g * (tbase - tair)
    theta = np.r_[tbase - tair, solve_banded((1, 1), ab, rhs)]
    q = g * (theta[0] - theta[1]) + loss[0] * theta[0]
    dissipated = loss @ theta + h[-1] * area * theta[-1]
    return theta + tair, q, float(abs(q - dissipated) / q)


def physical(mode, coeff, g):
    d, length, k, tbase, tair = g
    if mode == "h_field":
        return np.exp(coeff), k, d, length, tbase, tair
    return np.exp(coeff[:1]), k, d, length, tair + 20 * np.exp(coeff[1]), tair


def jacobian(fn, point):
    return np.stack(
        [(fn(point + e) - fn(point - e)) / (2e-4) for e in np.eye(len(point)) * 1e-4], axis=1
    )


def fit(mode, observed, g, mean, cov):
    chol = np.linalg.cholesky(cov)

    def predict(coeff, coords):
        return analytic(*physical(mode, coeff, g), coords)[0]

    def residual(coeff):
        return np.r_[
            (predict(coeff, CAL[mode]) - observed) / NOISE[mode],
            np.linalg.solve(chol, coeff - mean),
        ]

    lower = np.log([8] * 4) if mode == "h_field" else np.log([8, 0.8])
    upper = np.log([100] * 4) if mode == "h_field" else np.log([100, 4.0])
    opt = least_squares(residual, mean, bounds=(lower, upper), xtol=1e-11, ftol=1e-11, gtol=1e-11)
    assert opt.success
    postcov = np.linalg.inv(opt.jac.T @ opt.jac)
    j = jacobian(lambda p: predict(p, HOLD[mode]), opt.x)
    sd = np.sqrt(np.einsum("ij,jk,ik->i", j, postcov, j) + NOISE[mode] ** 2)
    data_j = jacobian(lambda p: predict(p, CAL[mode]) / NOISE[mode], opt.x)
    return opt.x, postcov, predict(opt.x, HOLD[mode]), sd, np.linalg.svd(data_j, compute_uv=False)


def verify(d, p, r):
    assert d["nodes_m"].shape == (20, 257)
    np.testing.assert_array_equal(d["nodes_m"], d["geometry"][:, 1, None] * np.linspace(0, 1, 257))
    np.testing.assert_array_equal(
        d["connectivity"], np.column_stack([np.arange(256), np.arange(1, 257)])
    )
    for mode in MODES:
        for i, g in enumerate(d["geometry"]):
            t, q, e = native(*physical(mode, d[f"{mode}_coeff"][i], g))
            np.testing.assert_allclose(t, d[f"{mode}_field"][i], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(q, d[f"{mode}_flux"][i], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(e, d[f"{mode}_energy"][i], rtol=1e-2, atol=1e-10)
        prior = d[f"{mode}_coeff"][:12]
        mean = prior.mean(0)
        cov = np.cov(prior, rowvar=False) + 0.03 * np.eye(prior.shape[1])
        np.testing.assert_array_equal(mean, p[f"{mode}_prior_mean"])
        np.testing.assert_array_equal(cov, p[f"{mode}_prior_cov"])
        geom = d["geometry"].copy()
        if mode == "base_bc":
            geom[:, 3] = np.nan
        fits = [fit(mode, d[f"{mode}_cal"][i], geom[i], mean, cov) for i in range(20)]
        coeff, postcov, pred, sd, sv = map(np.stack, zip(*fits, strict=True))
        for k, v in (("coeff", coeff), ("cov", postcov), ("pred", pred), ("sd", sd), ("sv", sv)):
            np.testing.assert_allclose(v, p[f"{mode}_{k}"], rtol=2e-5, atol=2e-6)
        # Exact archived means/covs reproduce report without a second fit’s numerical variability.
        coeff, postcov, pred, sd, sv = [
            p[f"{mode}_{k}"] for k in ("coeff", "cov", "pred", "sd", "sv")
        ]
        base = np.stack([analytic(*physical(mode, mean, g), HOLD[mode])[0] for g in geom])
        y = d[f"{mode}_hold"]
        mult = float(np.max(abs(pred[12:16] - y[12:16]) / sd[12:16]))
        np.testing.assert_allclose(mult, p[f"{mode}_dev_multiplier"], rtol=1e-12)
        for role, ids in (("train", range(12)), ("dev", range(12, 16)), ("locked", range(16, 20))):
            ids = list(ids)
            error = pred[ids] - y[ids]
            covered = abs(error) <= mult * sd[ids]
            actual = {
                "temperature_rmse_K": np.sqrt(np.mean(error**2)),
                "prior_baseline_rmse_K": np.sqrt(np.mean((base[ids] - y[ids]) ** 2)),
                "relative_parameter_rmse": np.sqrt(
                    np.mean((np.exp(coeff[ids] - d[f"{mode}_coeff"][ids]) - 1) ** 2, axis=0)
                ),
                "mean_predictive_interval_radius_K": np.mean(mult * sd[ids]),
                "empirical_coverage": covered.mean(),
                "simultaneous_coverage": np.all(covered, axis=1).mean(),
                "mean_log_parameter_sd": np.sqrt(np.diagonal(postcov[ids], axis1=1, axis2=2)).mean(
                    0
                ),
                "data_jacobian_condition_range": [
                    np.min(sv[ids, 0] / sv[ids, -1]),
                    np.max(sv[ids, 0] / sv[ids, -1]),
                ],
            }
            for k, v in actual.items():
                np.testing.assert_allclose(v, r["metrics"][mode][role][k], rtol=1e-10, atol=1e-12)
    assert r["decision"] == "REVIEW"
    return True


def stage(compact, output):
    src = read_zip(compact)
    assert sha(src["data.npz"]) == DATA_SHA and sha(src["inference.npz"]) == INF_SHA
    d, p = arrays(src["data.npz"]), arrays(src["inference.npz"])
    r = json.loads(src["report.json"])
    assert r["sha256"] == {"data": DATA_SHA, "inference": INF_SHA}
    verify(d, p, r)
    assert all(not any(t in v for t in BAD) for v in src.values())
    dest = output / "assets/datasets" / NAME
    dest.mkdir(parents=True, exist_ok=False)
    normal, splits = {}, {}
    for role in ("train", "dev", "locked"):
        ids = d[role]
        assert r["groups"][role] == ids.tolist()
        g = d["geometry"][ids]
        cols = {
            "configuration_id": ids,
            "diameter_m": g[:, 0],
            "length_m": g[:, 1],
            "conductivity": g[:, 2],
            "known_or_truth_base_temperature_C": g[:, 3],
            "ambient_temperature_C": g[:, 4],
            "nodes_m": d["nodes_m"][ids],
            "connectivity": np.broadcast_to(d["connectivity"], (len(ids), 256, 2)),
        }
        for mode in MODES:
            for k in ("coeff", "field", "cal", "hold", "flux", "energy"):
                cols[f"{mode}_{k}"] = d[f"{mode}_{k}"][ids]
            for k in ("coeff", "cov", "pred", "sd", "sv"):
                cols[f"{mode}_posterior_{k}"] = p[f"{mode}_{k}"][ids]
            cols[f"{mode}_dev_multiplier"] = np.full(len(ids), p[f"{mode}_dev_multiplier"])
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original distinct paired civilian cylinder geometry groups",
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
            "schema": "pinneapple.civil_rod_inverse_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
            "original_data_sha256": DATA_SHA,
            "original_inference_sha256": INF_SHA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
            "trained_neural_model": False,
            "geometry": "Actual 20 paired axial meshes, 257 nodes / 256 segments, circular dimensions; no 3D CAD",
        },
    )
    units = {
        "diameter_m": "m",
        "length_m": "m",
        "conductivity": "W/(m*K)",
        "known_or_truth_base_temperature_C": "degC",
        "ambient_temperature_C": "degC",
        "nodes_m": "m",
    }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Civil low-temperature rod inverse, paired axial meshes and MAP archive",
        "description": "40 actual native FV fields on 20 paired cylindrical geometries with 257 nodes/256 segments; original local MAP and Laplace covariance, no trained neural model.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW, local sensitivity not global identifiability; exact archived original metrics and masked unknown base inference replayed.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil", "thermal", "inverse", "geometry"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original 12/4/4 independent paired geometry groups; base truth masked before base_bc inference.",
        "columns": {
            k: {
                "unit": units.get(
                    k,
                    "degC"
                    if k.endswith(("_field", "_cal", "_hold", "_pred"))
                    else "W"
                    if k.endswith("_flux")
                    else "1",
                ),
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original source geometry, observation, numerical field or MAP posterior summary",
            }
            for k in cols
        },
        "publication_blockers": [],
        "inference_artifact": "inference.npz",
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    manifest = output / "manifest.fragment.json"
    fragment = json.loads(manifest.read_text())
    fragment["datasets"][NAME] = entry
    dump(manifest, fragment)
    print(
        NAME,
        DATA_SHA,
        INF_SHA,
        "40 native fields and MAP fits + six group summaries replayed",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("stage", type=Path)
    a = p.parse_args()
    stage(a.compact, a.stage)
