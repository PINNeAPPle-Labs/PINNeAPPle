"""Stage exact aggregate-only historical log-view statistical archive."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_historical_log_views_forecast"
DATASET = NAME + "_data"
SOURCE = "a067ff43af43e9f8010229d5d13df7a194b804cb"
FINAL = "3705d81d6037b1d9cbad8d0aa7b792716e54035f"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3958"
CP_SHA = "72d813b8618f8a226e7f8d9c821f4c546ad9ef7a5a41a0ab503a39b5996c89b9"
DATA_SHA = "94873cb555891316efbbb34734fd070751fae5d5bcfff4f7fca89f687d0b0768"
ORIGINAL_SHA = "09b4eb71295752705e472ebefeac9d2afab4177b7a818af795dea62744a48eb2"
HORIZONS = (1, 2, 3, 5, 7)


def stage(compact, native, out):
    import torch
    from torch import nn

    src = read_zip(compact)
    raw = read_zip(native)["data.npz"]
    cp = src["model.pt"]
    assert raw == src["data.npz"] and sha(raw) == DATA_SHA and sha(cp) == CP_SHA
    for k, digest in json.loads(src["sha256.json"]).items():
        assert sha(src[k]) == digest
    assert set(src) == {
        "curve.npz",
        "data.npz",
        "data.sha256",
        "historical_backtest.png",
        "locked_predictions.npz",
        "model.pt",
        "normalizers.npz",
        "report.json",
        "sha256.json",
        "source.json",
        "windows.npz",
    }
    meta = json.loads(src["source.json"])
    assert meta["sha256"] == ORIGINAL_SHA and meta["license"].startswith("CC0-1.0")
    d = arrays(raw)
    assert set(d) == {"dates", "summed_views", "entries", "values"}
    assert (
        len(d["dates"]) == 205 and d["dates"][0] == "2017-11-14" and d["dates"][-1] == "2018-06-14"
    )
    assert (
        d["entries"].sum() == 40949
        and np.all(d["entries"] <= 200)
        and np.all(d["summed_views"] > 0)
    )
    np.testing.assert_array_equal(np.log10(d["summed_views"]), d["values"])
    assert len(meta["study"]["missing_days"]) == 8
    report = json.loads(src["report.json"])
    assert report["status"] == "REJECT" and report["source_sha256"] == ORIGINAL_SHA
    blocks = {
        "train": ("2017-11-14", "2018-02-14"),
        "dev": ("2018-02-15", "2018-04-07"),
        "locked": ("2018-04-08", "2018-06-14"),
    }
    norm = arrays(src["normalizers.npz"])
    mask = (d["dates"] >= blocks["train"][0]) & (d["dates"] <= blocks["train"][1])
    assert float(norm["center"]) == float(d["values"][mask].mean()) and float(
        norm["scale"]
    ) == float(d["values"][mask].std())
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    net = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 5))
    net.load_state_dict(state["state_dict"], strict=True)
    net.eval()
    inputs = [f"obs_{i:02d}" for i in range(16)]
    outputs = [f"historical_logview_h{h}" for h in HORIZONS]
    original_windows = arrays(src["windows.npz"])
    assert set(original_windows) == {f"{role}_{k}" for role in blocks for k in ("x", "y", "origin")}
    predictions = arrays(src["locked_predictions.npz"])
    assert set(predictions) == {
        "model",
        "ridge",
        "persistence",
        "seasonal",
        "train_mean",
        "target",
        "origin",
        "halfwidth",
    }
    normal, splits = {}, {}
    for role, (lo, hi) in blocks.items():
        selected = (d["dates"] >= lo) & (d["dates"] <= hi)
        days = d["dates"][selected]
        y = d["values"][selected]
        cal = days.astype("datetime64[D]").astype(int)
        idx = [
            t
            for t in range(15, len(y) - max(HORIZONS))
            if np.all(np.diff(cal[t - 15 : t + max(HORIZONS) + 1]) == 1)
        ]
        x = np.array([y[t - 15 : t + 1] for t in idx])
        target = np.array([y[t + np.asarray(HORIZONS)] for t in idx])
        origin = days[idx]
        for k, v in (("x", x), ("y", target), ("origin", origin)):
            np.testing.assert_array_equal(original_windows[f"{role}_{k}"], v)
        if role == "dev":
            with torch.no_grad():
                pred = net(
                    torch.as_tensor(
                        (x - float(norm["center"])) / float(norm["scale"]), dtype=torch.float32
                    )
                ).numpy() * float(norm["scale"]) + float(norm["center"])
            np.testing.assert_array_equal(
                np.quantile(abs(pred - target), 0.9, axis=0, method="higher"), norm["dev_halfwidth"]
            )
        if role == "locked":
            np.testing.assert_array_equal(predictions["target"], target)
            np.testing.assert_array_equal(predictions["origin"], origin)
        rows = {
            **{k: x[:, i] for i, k in enumerate(inputs)},
            **{k: target[:, i] for i, k in enumerate(outputs)},
            "origin_date": origin,
        }
        normal.update({f"{role}__{k}": v for k, v in rows.items()})
        assert len(x) == report["window_counts"][role]
        splits[role] = {
            "n": len(x),
            "description": "Exact original contiguous historical windows with no block crossing",
        }
    assert all(not any(t in b for t in BAD) for b in src.values())
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True, exist_ok=False)
    ddir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_historical_log_views_forecast",
            "normalizers": {k: v.tolist() for k, v in norm.items()},
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for k, b in src.items():
            if k == "model.pt":
                continue
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    lineage = {
        "original_data_sha256": DATA_SHA,
        "original_checkpoint_sha256": CP_SHA,
        "source_snapshot_sha256": ORIGINAL_SHA,
        "source_snapshot_commit": "5dc260b68ed054ba460b53817faa0158e9367c5f",
        "source_url": meta["source"],
        "source_attribution": meta["license"],
        "source_rows_retrieved": False,
        "aggregate_only": True,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.forecast_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
            "source_archive_sha256": sha(compact.read_bytes()),
            **lineage,
            "publication_blockers": [],
            "geometry": None,
        },
    )
    metrics = {}
    for h, v in report["metrics"].items():
        for k, val in v["rmse_log10_units"].items():
            metrics[f"locked/h{h}_rmse_{k}"] = val
        metrics[f"locked/h{h}_coverage"] = v["coverage"]
        metrics[f"locked/h{h}_bias"] = v["model_bias"]
    title = "Historical nonidentifying log10 daily aggregate-view forecast audit"
    tr = TrustReport(
        [
            checagem_booleana("original historical baseline gate", False, critica=True),
            checagem_booleana("independent physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact archived retrospective checkpoint, no refitting.",
        "inputs": [{"name": k, "unit": "1"} for k in inputs],
        "outputs": [{"name": k, "unit": "1"} for k in outputs],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in inputs
        },
        "known_limitations": [
            "Original REJECT; all horizons lose persistence; original coverage 0 retained.",
            "205 historical aggregate dates, 8 missing calendar days retained; no interpolation.",
            "No raw individual records, media, prospective use, platform optimization, engineering or physical qualification.",
        ],
        "architecture": "16→16→5 GELU MLP, train-only normalization",
        "architecture_config": {"layers": [16, 16, 5]},
        "training_config": {"epochs": 80, "seed": 11917, "train_only_scaling": True},
        "cost": {"trainable_parameters": 357},
        "validation_metrics": metrics,
        "reference_source": "Original archived nonidentifying aggregate daily observations, strict historical blocks",
        "data_lineage": {
            "dataset": DATASET,
            **lineage,
            "original_report": report,
            "source_commit": SOURCE,
            "final_evidence_commit": FINAL,
        },
        "provenance": {
            "solver": "original historical statistical audit",
            "seed": 11917,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA_SHA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "research", "forecast"],
        "trust_report": tr.to_dict(),
    }
    dump(mdir / "model_card.json", card)

    def specs(p):
        return {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in p.iterdir()
        }

    common = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
    }
    m = {
        **common,
        "adapter": "external_historical_log_views_forecast",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "forecast"],
        "guard_metrics": ["locked/h1_rmse_model", "locked/h7_rmse_model"],
        "card_tolerance": 1e-5,
        "trust_decision": "REJECT",
        "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "model",
        "files": specs(mdir),
    }
    data = {
        **common,
        "title": title + " reference data",
        "description": "Original nonidentifying date/summed view/entry aggregates and exact historical causal windows.",
        "license": "CC0-1.0",
        "source": meta["source"],
        "citation": meta["license"],
        "verification": "Original retrospective metrics, REJECT; no prospective claim",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "forecast"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original contiguous calendar windows entirely inside disjoint historical blocks, no imputation.",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(normal["train__" + k].dtype),
                "description": "Original aggregate causal observation, output or origin date",
            }
            for k in rows
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP_SHA, DATA_SHA, splits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.output)
