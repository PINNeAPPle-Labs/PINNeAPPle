"""Archive original independent scalar inverse study; no neural checkpoint."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_inverse_heat_spectral_data"
SOURCE = "857107e129179e6fea972bc1640a94ba82d0fedf"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3986"
DATA = "701ae1ab727b9f31bf1818e3e7929ee8e213052affa4bd2cafdee5e0d56fc7bc"
INF = "c8aa3c600d25c3c24eb59f2bc720606b7ff89a16e016acc0cb73b80b62cabbb4"


def stage(compact, raw, posterior, out):
    s = read_zip(compact)
    r = json.loads(s["report.json"])
    d = arrays(s["dataset.npz"])
    p = arrays(s["posterior.npz"])
    assert s["dataset.npz"] == raw.read_bytes() and sha(s["dataset.npz"]) == DATA
    assert s["posterior.npz"] == posterior.read_bytes() and sha(s["posterior.npz"]) == INF
    assert r["hashes"] == {"dataset.npz": DATA, "posterior.npz": INF} and r["decision"] == "REJECT"
    assert p["masses"].shape == (80, 801) and p["predicted_fields"].shape == (80, 60, 100)
    np.testing.assert_allclose(p["masses"].sum(1), 1, atol=1e-14)
    assert np.all(p["masses"] >= 0)
    np.testing.assert_array_equal(d["readings"][0], d["legacy_truth"][:, None] + d["noises"][None])
    np.testing.assert_array_equal(
        d["readings"][1], d["spectral_truth"][:, None] + d["noises"][None]
    )
    assert d["native_fields"].shape == (5, 60, 100)
    for i, row in enumerate(r["results"]):
        assert row["source"] == (
            "legacy_fv_readings" if i < 40 else "independent_spectral_readings"
        )
        case = (i % 40) // 8
        seed = (i % 8) // 2
        bounded = i % 2 == 0
        assert (
            row["case"] == case
            and row["seed"] == seed
            and row["mode"] == ("bounded" if bounded else "broad")
        )
        grid = p["grid"]
        prob = p["masses"][i]
        med, lo, hi = np.interp([0.5, 0.05, 0.95], np.cumsum(prob), grid)
        if bounded:
            assert not np.any(prob[(grid < 5) | (grid > 100)])
        width = max(med - lo, hi - med) * r["dev_inflation"]
        low = max(5 if bounded else 1, med - width)
        high = min(100 if bounded else 300, med + width)
        h = d["fixed_parameters"][case, 1]
        for k, v in {
            "true_h": h,
            "estimated_h": med,
            "relative_error": abs(med - h) / h,
            "prior_median_error": abs(r["prior_median"] - h) / h,
            "covered": low <= h <= high,
            "field_rmse": np.sqrt(
                np.mean((p["predicted_fields"][i] - d["native_fields"][case]) ** 2)
            ),
        }.items():
            np.testing.assert_allclose(v, row[k], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose([low, high], row["inflated_interval"], rtol=1e-10)
    for key, stats in r["stats"].items():
        rows = [
            row
            for row in r["results"]
            if "_".join([row["source"], row["kind"], row["mode"]]) == key
        ]
        assert len(rows) in (8, 12)
        for k, v in stats.items():
            np.testing.assert_allclose(np.mean([row[k] for row in rows]), v, rtol=1e-12, atol=1e-12)
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    # Row groups are physical independent configurations, not repeated observations.
    roles = {"train": 12, "dev": 4, "locked": 5}
    normal = {}
    for role, n in roles.items():
        if role == "locked":
            params = d["fixed_parameters"]
            noisy = d["readings"][1, :, 0]
            truth = d["spectral_truth"]
        else:
            sl = slice(0, 12) if role == "train" else slice(12, 16)
            params = d["training_parameters"] if role == "train" else d["dev_parameters"]
            noisy = d["train_dev_noisy"][sl]
            truth = d["train_dev_truth"][sl]
        cols = {
            "configuration_id": np.arange(n)
            + (0 if role == "train" else 12 if role == "dev" else 16),
            "power_W": params[:, 0],
            "truth_h": params[:, 1],
            "example_noisy_observation_K": noisy,
            "example_truth_K": truth,
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
    np.savez_compressed(dest / "data.npz", **normal)
    (dest / "inference.npz").write_bytes(s["posterior.npz"])
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("dataset.npz", "posterior.npz", "report.json", "inverse.png"):
            b = s[k]
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.inverse_spectral_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_data_sha256": DATA,
            "original_inference_sha256": INF,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REJECT",
            "trained_neural_model": False,
            "geometry": "Actual mathematical rectangular grid, no CAD",
            "publication_blockers": [],
        },
    )
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original independent spectral plate inverse posterior archive",
        "description": "12/4/5 independent train/dev/locked physical groups, five fixed locked groups with four seeds, two sources and two modes (80 actual posteriors), exact native fields and posterior masses. REJECT and effectively vacuous inflated predictive intervals.",
        "license": "apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT, exact posterior quantiles, field residuals and original result aggregate replay; no physical qualification.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical", "inverse"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            k: {
                "n": n,
                "description": "Original distinct physical groups; representative observations only, all repeats and source modes in evidence/inference",
            }
            for k, n in roles.items()
        },
        "split_rule": "Original 12/4/5 independent physical groups, repetitions not new groups",
        "columns": {
            k: {
                "unit": {"power_W": "W", "truth_h": "W/(m^2*K)", "configuration_id": "1"}.get(
                    k, "K"
                ),
                "dtype": str(v.dtype),
                "description": "Original group identity or representative observation",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "inference_artifact": "inference.npz",
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    manifest = out / "manifest.fragment.json"
    frag = json.loads(manifest.read_text())
    frag["datasets"][NAME] = entry
    dump(manifest, frag)
    print(NAME, "80 posterior quantile/field error rows + 8 aggregate metrics groups replayed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw", "posterior", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.posterior, a.out)
