"""Verify and stage the original civilian thin plate numerical posterior archive."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.fft import dctn, idctn
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

NAME = "campaign_civil_plate_inverse_data"
SOURCE = "1b795bc2dd369fb41ec221066e24454dcf5e9434"
FINAL = "bb1e7fc4f9b3867cb85251afa50763b6945fce86"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3962"
DATA_SHA = "ff98c46d13501013453ee473e17f45dc409ab73c7c451617822e987face91e18"
INF_SHA = "d7b229d38f78e3bfc92098e7d9e65fbca37ef99d7da4d45b08b63ba8ea77a65c"


def region(g):
    lx, ly, _, _, cx, cy, wx, wy, _, _ = g
    return cx * lx - wx / 2, cx * lx + wx / 2, cy * ly - wy / 2, cy * ly + wy / 2


def fv(g, h, nx, ny):
    lx, ly, t, k, _, _, wx, wy, p, air = g
    dx, dy = lx / nx, ly / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    a, b, c, d = region(g)
    ox = np.maximum(0, np.minimum(x + dx / 2, b) - np.maximum(x - dx / 2, a))
    oy = np.maximum(0, np.minimum(y + dy / 2, d) - np.maximum(y - dy / 2, c))
    source = p / (wx * wy) * np.outer(oy, ox) / (dx * dy)
    ex = 4 * np.sin(np.arange(nx) * np.pi / (2 * nx)) ** 2 / dx**2
    ey = 4 * np.sin(np.arange(ny) * np.pi / (2 * ny)) ** 2 / dy**2
    rise = idctn(
        dctn(source, norm="ortho") / (k * t * (ey[:, None] + ex[None, :]) + 2 * h), norm="ortho"
    )
    return x, y, rise + air


def sample(g, h, xy):
    x, y, f = fv(g, h, 48, 30)
    return RegularGridInterpolator((y, x), f, bounds_error=True)(xy[:, ::-1])


def verify(d, p, r):
    assert d["geometry"].shape == (20, 10) and d["field"].shape == (20, 60, 96)
    assert d["sensor_xy"].shape == (20, 12, 2)
    np.testing.assert_array_equal(
        d["sensor_xy"], d["fraction_xy"][None, :, :] * d["geometry"][:, None, :2]
    )
    center = float(np.log(d["h"][:12]).mean())
    std = max(0.3, float(2 * np.log(d["h"][:12]).std(ddof=1)))
    np.testing.assert_array_equal(center, p["prior_center"])
    np.testing.assert_array_equal(std, p["prior_std"])
    grid, table = p["h_grid"], p["table_h"]
    np.testing.assert_array_equal(grid, np.geomspace(4, 60, 161))
    np.testing.assert_array_equal(table, [4, 6, 9, 13, 19, 28, 40, 60])
    for i, g in enumerate(d["geometry"]):
        xy = d["sensor_xy"][i]
        gp = np.stack([sample(g, h, xy) for h in grid])
        tp = np.stack([sample(g, h, xy) for h in table])
        np.testing.assert_allclose(gp, p["direct_predictions"][i], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(tp, p["table_predictions"][i], rtol=1e-10, atol=1e-10)
        _, _, f = fv(g, grid[np.argmax(p["direct_weights"][i])], 96, 60)
        np.testing.assert_allclose(f, p["map_fields"][i], rtol=1e-10, atol=1e-10)
    for mode, offset in (("direct", 1), ("table", 101)):
        noisy = []
        for i, _g in enumerate(d["geometry"]):
            if mode == "direct":
                pred = p["direct_predictions"][i]
            else:
                tp = p["table_predictions"][i]
                pred = np.stack([np.interp(grid, table, tp[:, j]) for j in range(12)], axis=1)
            lw = (
                -0.5 * np.sum(((pred[:, :8] - d["observed"][i, :8]) / 0.5) ** 2, axis=1)
                - 0.5 * ((np.log(grid) - center) / std) ** 2
            )
            w = np.exp(lw - logsumexp(lw))
            np.testing.assert_allclose(w, p[f"{mode}_weights"][i], rtol=1e-12, atol=1e-14)
            rng = np.random.default_rng(12317 + i + offset)
            ix = rng.choice(len(grid), 2048, p=w)
            np.testing.assert_array_equal(grid[ix], p[f"{mode}_draws"][i])
            mu = w @ pred
            np.testing.assert_allclose(mu, p[f"{mode}_mean"][i], rtol=1e-12, atol=1e-12)
            noisy.append(pred[ix, 8:] + 0.5 * rng.normal(size=(2048, 4)))
        mean = p[f"{mode}_mean"]
        lower, upper = np.quantile(noisy, [0.05, 0.95], axis=1)
        width = np.maximum(mean[:, 8:] - lower, upper - mean[:, 8:])
        factor = max(
            1.0,
            float(
                np.quantile(
                    abs(d["observed"][12:16, 8:] - mean[12:16, 8:]) / width[12:16],
                    0.9,
                    method="higher",
                )
            ),
        )
        np.testing.assert_allclose(factor, r["dev_interval_factor"][mode], rtol=1e-10)
        np.testing.assert_allclose(width * factor, p[f"{mode}_width"], rtol=1e-10, atol=1e-10)
        for i in range(16, 20):
            wanted = r["locked"][str(i)][mode]
            interval = np.quantile(p[f"{mode}_draws"][i], [0.05, 0.5, 0.95])
            np.testing.assert_array_equal(interval, wanted["h_90"])
            _, _, field = fv(d["geometry"][i], grid[np.argmax(p[f"{mode}_weights"][i])], 96, 60)
            metrics = {
                "h_relative_error": abs(interval[1] - d["h"][i]) / d["h"][i],
                "heldout_sensor_rmse_C": np.sqrt(np.mean((mean[i, 8:] - d["truth"][i, 8:]) ** 2)),
                "map_hotspot_abs_error_C": abs(field.max() - d["field"][i].max()),
                "noisy_coverage": np.mean(
                    abs(d["observed"][i, 8:] - mean[i, 8:]) <= p[f"{mode}_width"][i]
                ),
            }
            for k, v in metrics.items():
                np.testing.assert_allclose(v, wanted[k], rtol=1e-9, atol=1e-10)
    assert r["status"] == "REVIEW"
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
    assert all(not any(t in v for t in BAD) for v in src.values())
    dest = output / "assets/datasets" / NAME
    dest.mkdir(parents=True, exist_ok=False)
    normal, splits = {}, {}
    for role, ids in (
        ("train", np.arange(12)),
        ("dev", np.arange(12, 16)),
        ("locked", np.arange(16, 20)),
    ):
        assert r["groups"][role] == ids.tolist()
        g = d["geometry"][ids]
        columns = {
            "configuration_id": ids,
            "length_x_m": g[:, 0],
            "length_y_m": g[:, 1],
            "thickness_m": g[:, 2],
            "conductivity": g[:, 3],
            "heater_fraction_xy": g[:, 4:6],
            "heater_size_m": g[:, 6:8],
            "heater_power_W": g[:, 8],
            "ambient_temperature_C": g[:, 9],
            "h_true": d["h"][ids],
            "sensor_xy_m": d["sensor_xy"][ids],
            "sensor_truth_C": d["truth"][ids],
            "sensor_observed_C": d["observed"][ids],
            "field_x_centers_m": g[:, 0, None] * d["field_x_fraction"],
            "field_y_centers_m": g[:, 1, None] * d["field_y_fraction"],
            "spectral_truth_field_C": d["field"][ids],
            "direct_map_field_C": p["map_fields"][ids],
        }
        for mode in ("direct", "table"):
            columns[f"{mode}_heldout_mean_C"] = p[f"{mode}_mean"][ids, 8:]
            columns[f"{mode}_heldout_width_K"] = p[f"{mode}_width"][ids]
            columns[f"{mode}_h_median"] = np.median(p[f"{mode}_draws"][ids], axis=1)
        normal.update({f"{role}__{k}": v for k, v in columns.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original distinct synthetic thin-plate configurations; independent held-out sensors",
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
            "schema": "pinneapple.civil_plate_inverse_research/1",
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
            "geometry": "Actual geometry dimensions, 12 sensor points, original 96×60 structured cell-center sample axes; no explicit CAD or connectivity artifact",
        },
    )
    units = {
        "length_x_m": "m",
        "length_y_m": "m",
        "thickness_m": "m",
        "conductivity": "W/(m*K)",
        "heater_size_m": "m",
        "heater_power_W": "W",
        "ambient_temperature_C": "degC",
        "h_true": "W/(m^2*K)",
        "sensor_xy_m": "m",
        "sensor_truth_C": "degC",
        "sensor_observed_C": "degC",
        "field_x_centers_m": "m",
        "field_y_centers_m": "m",
        "spectral_truth_field_C": "degC",
        "direct_map_field_C": "degC",
        "direct_heldout_mean_C": "degC",
        "table_heldout_mean_C": "degC",
        "direct_heldout_width_K": "K",
        "table_heldout_width_K": "K",
        "direct_h_median": "W/(m^2*K)",
        "table_h_median": "W/(m^2*K)",
    }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Civil thin plate independent h inverse study; numerical geometry, sensors and posterior",
        "description": "20 original synthetic plate configurations with defined source geometry, independent spectral 96×60 fields, direct FV MAP fields and actual two-mode posterior. Not CAD or pretrained neural model.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; 161-point direct and 8-knot table grid likelihood/draws and held-out metrics reproduced. No experimental or physical qualification.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil", "thermal", "inverse", "geometry"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original independent configuration groups (12/4/4), four sensors not used in calibration.",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original numerical geometry, field, sensor or posterior summary",
            }
            for k in columns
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
        "all direct/table grid predictions, original sampled posteriors and locked summaries reverified",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.output)
