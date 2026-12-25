"""Stage the original dimensionless forecast checkpoint and native trajectories."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana
from pinneapple_hub.zoo._forecast_research import HORIZONS, INPUTS, OUTPUTS

NAME = "campaign_double_well_forecast"
DATASET = NAME + "_data"
SOURCE = "5e43fb4cdf144dc0daa0d78153b7d5cf4d6765a6"
FINAL = "7aea982790c17fa444d1fc957928871dbfbd1c6f"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3947"
CHECKPOINT = "54748cc5e5582330126e9c99a91fb8890c89a50ddd11f57558726a1359219e5b"
RAW_DATA = "1545817524a11489270a12702d302aa46683461eb204cf3f6afa17031be82331"
BAD = (b"/workspace/", b"/home/agent/", b"libfile_", b"HF_TOKEN", b"ghp_", b"Authorization:")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def arrays(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        return dict(f)


def stage(source, output):
    import torch

    mdir = output / "assets/models" / NAME
    ddir = output / "assets/datasets" / DATASET
    mdir.mkdir(parents=True, exist_ok=False)
    ddir.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(source) as z:
        original = {n.removeprefix("campaign/"): z.read(n) for n in z.namelist()
                    if n.startswith("campaign/") and not n.endswith("/")}
    cp, raw = original["model.pt"], original["data.npz"]
    assert sha(cp) == CHECKPOINT and sha(raw) == RAW_DATA
    assert original["model_card.json"] and all(not any(t in b for t in BAD) for b in original.values())
    card = json.loads(original["model_card.json"])
    assert card["decision"] == "REJECT" and tuple(card["horizons"]) == HORIZONS
    d = arrays(raw)
    assert d["state"].shape == d["obs"].shape == (20, 512)
    assert np.isfinite(d["state"]).all() and np.isfinite(d["obs"]).all()
    assert np.isclose(d["noise_scale"], 0.1 * d["state"][d["train"]].std(), rtol=0, atol=1e-14)
    weights = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    assert sum(v.numel() for k, v in weights.items() if k not in ("mean", "std")) == 6792
    normal, metrics, splits = {}, {}, {}
    for role, groups in (("train", list(range(12))), ("dev", list(range(12, 16))), ("locked", list(range(16, 20)))):
        assert d[role].tolist() == groups
        origins = np.array([(g, t) for g in groups for t in range(31, 512 - max(HORIZONS), 2)])
        x = np.array([d["obs"][g, t - 31:t + 1] for g, t in origins])
        y = np.array([d["obs"][g, t + np.array(HORIZONS)] for g, t in origins])
        a = arrays(original[f"{role}_predictions.npz"])
        assert np.array_equal(origins, a["origins"]) and np.array_equal(y, a["truth"])
        assert np.array_equal(a["radius"], card["validation_radius"])
        if role == "train":
            assert np.array_equal(weights["mean"].numpy(), x.mean(0).astype(np.float32))
            assert np.array_equal(weights["std"].numpy(), x.std(0).astype(np.float32))
        if role == "dev":
            scores = np.sort(np.abs(a["predicted"] - y), axis=0)
            k = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * .9)) - 1)
            assert np.array_equal(scores[k], a["radius"])
        rows = {**{key: x[:, i] for i, key in enumerate(INPUTS)},
                **{key: y[:, i] for i, key in enumerate(OUTPUTS)},
                "trajectory_id": origins[:, 0], "origin_index": origins[:, 1]}
        for key, v in rows.items():
            normal[f"{role}__{key}"] = v
        splits[role] = {"n": len(x), "description": "Disjoint original trajectory groups; exact causal window extraction"}
        metrics.update({f"{role}/rmse_h{h}": card["metrics"][role]["rmse"]["model"][i]
                        for i, h in enumerate(HORIZONS)})
        metrics.update({f"{role}/coverage_h{h}": card["metrics"][role]["coverage"][i]
                        for i, h in enumerate(HORIZONS)})
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(mdir / "config.json", {"adapter": "external_double_well_forecast",
                                "validation_radius": card["validation_radius"],
                                "original_verification": {"research_verdict": "REJECT"}})
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        members = []
        for name, raw in original.items():
            if name == "model.pt":
                continue
            z.writestr(name, raw)
            members.append({"name": name, "sha256": sha(raw), "size": len(raw)})
    dump(ddir / "evidence.json", {"schema": "pinneapple.forecast_research/1", "members": members,
                                 "source_archive_sha256": sha(source.read_bytes()), "source_pr": PR,
                                 "source_commit": SOURCE, "final_evidence_commit": FINAL,
                                 "original_data_sha256": RAW_DATA, "original_checkpoint_sha256": CHECKPOINT,
                                 "publication_blockers": [], "geometry": None,
                                 "geometry_reason": "dimensionless scalar trajectories, no CAD/mesh"})
    tr = TrustReport([checagem_booleana("original long horizon ridge comparison", False, critica=True),
                      checagem_booleana("independent physical qualification", None)], model=NAME)
    assert tr.decisao == "REJECT"
    title = "Dimensionless mathematical double-well forecast (archived research)"
    limitations = ["Original REJECT: ridge better at horizons 32, 64 and 128.",
                   "Empirical intervals calibrated on four development trajectories with overlapping windows; no formal guarantee.",
                   "External callable report six PASS/four NOT RUN is not physical verification.",
                   "No physical, industrial or deployment qualification; no geometry."]
    model_card = {
        "name": NAME, "version": "0.1.0", "task": title,
        "description": "Original float32 fixed 80-epoch forecast checkpoint, no retraining.",
        "inputs": [{"name": k, "unit": "1"} for k in INPUTS],
        "outputs": [{"name": k, "unit": "1"} for k in OUTPUTS],
        "validity_range": {k: [float(normal["train__"+k].min()), float(normal["train__"+k].max())] for k in INPUTS},
        "known_limitations": limitations,
        "architecture": "32→64→64→8 tanh MLP with original training-only standardization",
        "architecture_config": {"layers": [32, 64, 64, 8], "activation": "Tanh"},
        "training_config": {"epochs": 80, "seed": 10817, "groups": [12, 4, 4],
                            "training_only_scaling": True},
        "cost": {"trainable_parameters": 6792, "train_seconds": card["seconds"]},
        "validation_metrics": metrics,
        "reference_source": "Exact original synthetic dimensionless trajectories and disjoint observed windows",
        "data_lineage": {"dataset": DATASET, "original_checkpoint_sha256": CHECKPOINT,
                         "original_data_sha256": RAW_DATA, "original_report": card,
                         "original_reference_source": SOURCE, "final_evidence_commit": FINAL},
        "provenance": {"solver": "original Euler-Maruyama mathematical trajectory study",
                       "seed": 10817, "library_version": "1.2.0", "commit": SOURCE,
                       "data_hash": "sha256:" + RAW_DATA},
        "license": "apache-2.0", "citation": PR,
        "tags": ["experimental", "research", "forecast", "mathematical"], "trust_report": tr.to_dict(),
    }
    dump(mdir / "model_card.json", model_card)
    def specs(p):
        return {f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in p.iterdir()}
    common = {"version": "0.1.0", "revision": "v0.1.0", "published": False,
              "research_only": True, "source_pr": PR, "source_commit": SOURCE}
    manifest = {"models": {NAME: {**common, "adapter": "external_double_well_forecast",
        "dataset": DATASET, "task": title, "tier": "experimental", "group": "native research campaigns",
        "tags": ["experimental", "forecast"], "guard_metrics": ["locked/rmse_h128", "locked/coverage_h128"],
        "card_tolerance": 1e-5, "trust_decision": "REJECT", "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"), "repo_type": "model", "files": specs(mdir)}},
        "datasets": {DATASET: {**common, "title": title + " reference observations",
        "description": "Original native scalar trajectories plus exact causally extracted observed windows and predictions.",
        "license": "apache-2.0", "source": PR, "citation": PR,
        "verification": "Original grouped metrics reproduced; no physical qualification",
        "experimental": True, "tabular": True, "tags": ["experimental", "forecast"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"), "repo_type": "dataset",
        "splits": splits, "split_rule": "Original disjoint trajectory groups 12/4/4, history 32, stride 2, original horizons 1–128.",
        "columns": {k: {"unit": "1", "dtype": "int64" if k in ("trajectory_id", "origin_index") else "float64",
                        "description": "Original causal observed window or source index"}
                    for k in (*INPUTS, *OUTPUTS, "trajectory_id", "origin_index")},
        "publication_blockers": [], "files": specs(ddir)}}}
    dump(output / "manifest.fragment.json", manifest)
    print(NAME, CHECKPOINT, RAW_DATA, splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)
