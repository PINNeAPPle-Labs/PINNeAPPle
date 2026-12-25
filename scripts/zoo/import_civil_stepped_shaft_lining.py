"""Stage exact original coupled civil stepped shaft research data and checkpoint."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_stepped_shaft_lining"
DATASET = NAME + "_data"
SOURCE = "e3f7892de83c05820bac214a06c6dd4577bd5636"
FINAL = "7d1a25cc9798a263f0c54e995ed9fff492f21689"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3970"
CP = "0c7bf5774d8bb3c53c135f9f9133b16efbaabb573262f0a35ab75729c597dd18"
HASHES = "69db8317e1484f137745f1f07e3bec360e3846b0ca663fa4ded4ca5b645c6acd"
INPUTS = (
    ["center_x_m", "center_y_m", "center_z_m"]
    + [f"zone_{i}" for i in range(5)]
    + [
        "remaining_m",
        "backing_m",
        "exposure_K",
        "radial_scale",
        "axial_scale",
        "working_scale",
        "backing_scale",
        "peak_K",
        "prescribed_recession_m",
        "phase_rad",
    ]
)
IUNITS = ["m"] * 3 + ["1"] * 5 + ["m", "m", "K"] + ["1"] * 4 + ["K", "m", "rad"]
OUTPUTS = ["inner_K", "outer_K", "stored_J_m2", "heat_in_J_m2", "heat_out_J_m2", "lateral_J_m2"]
OUNITS = ["K", "K"] + ["J/m^2"] * 4


def features(d):
    n = len(d["area"])
    x = np.c_[
        d["centers"],
        np.eye(5)[d["zone"]],
        d["remaining"],
        d["backing"],
        d["exposure"],
        np.broadcast_to(d["parameters"], (n, 7)),
    ]
    y = np.c_[
        d["temperature"][:, 0],
        d["temperature"][:, -1],
        d["stored"],
        d["heat_in"],
        d["heat_out"],
        d["lateral"],
    ]
    return x, y, d["area"]


def stage(compact, native, out):
    import torch
    from torch import nn

    src = read_zip(compact)
    raw = read_zip(native)
    cp = src["model.pt"]
    assert (
        sha(cp) == CP
        and sha(src["native_hashes.json"]) == HASHES
        and src["native_hashes.json"] == raw["native_hashes.json"]
    )
    hashes = json.loads(src["native_hashes.json"])
    for k, digest in json.loads(src["sha256.json"]).items():
        assert sha(src.get(k, raw.get(k))) == digest
    r = json.loads(src["report.json"])
    assert r["status"] == "REJECT" and r["surface_lateral_sensitivity"] > 0.05
    assert r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    points = []
    for i in range(20):
        k = f"case_{i:02}.npz"
        assert sha(raw[k]) == hashes[k]
        d = arrays(raw[k])
        assert (
            d["vertices"].shape == (3240, 3)
            and d["faces"].shape == (1608, 3)
            and d["edges"].shape == (1608, 2)
            and d["temperature"].shape == (816, 12)
        )
        assert d["faces"].max() < 3240 and d["edges"].max() < 816
        points.append(features(d))
    norm = arrays(src["normalizers.npz"])
    x = np.concatenate([points[i][0] for i in range(12)])
    y = np.concatenate([points[i][1] for i in range(12)])
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(0), y.std(0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    z = (x - xm) / xs
    ridge = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ ((y - ym) / ys))
    for k, v in (("xm", xm), ("xs", xs), ("ym", ym), ("ys", ys), ("ridge", ridge)):
        np.testing.assert_allclose(norm[k], v, rtol=1e-10, atol=1e-10)
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    net = nn.Sequential(
        nn.Linear(18, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 6)
    )
    net.load_state_dict(state["state_dict"], strict=True)
    net.eval()

    def pred(x):
        with torch.no_grad():
            return net(torch.as_tensor((x - xm) / xs, dtype=torch.float32)).numpy() * ys + ym

    dx = np.concatenate([points[i][0] for i in range(12, 16)])
    dy = np.concatenate([points[i][1] for i in range(12, 16)])
    np.testing.assert_allclose(
        np.quantile(abs(pred(dx) - dy), 0.9, axis=0, method="higher"),
        norm["width"],
        rtol=1e-8,
        atol=1e-8,
    )
    lock = arrays(src["locked_predictions.npz"])
    lx = np.concatenate([points[i][0] for i in range(16, 20)])
    ly = np.concatenate([points[i][1] for i in range(16, 20)])
    np.testing.assert_array_equal(lock["truth"], ly)
    np.testing.assert_allclose(lock["prediction"], pred(lx), rtol=1e-9, atol=1e-7)
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    splits = {}
    normal = {}
    for role, ids in r["groups"].items():
        x, y, area = (np.concatenate([points[i][j] for i in ids]) for j in range(3))
        cols = {
            **{k: x[:, j] for j, k in enumerate(INPUTS)},
            **{k: y[:, j] for j, k in enumerate(OUTPUTS)},
            "configuration_id": np.repeat(ids, 816),
            "cell_id": np.tile(np.arange(816), len(ids)),
            "area_m2": area,
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {"n": len(x), "description": "All original cells of disjoint design groups"}
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_coupled_lining_research",
            "seed": 15117,
            "normalizers": {k: v.tolist() for k, v in norm.items()},
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    evidence = {k: v for k, v in raw.items() if k.startswith("case_") and k.endswith(".npz")}
    for k in (
        "native_hashes.json",
        "native.json",
        "sha256.json",
        "report.json",
        "normalizers.npz",
        "curve.npz",
        "locked_predictions.npz",
        "shaft.png",
    ):
        evidence[k] = src[k]
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in evidence.items():
            assert not any(t in v for t in BAD)
            z.writestr(k, v)
            members.append({"name": k, "sha256": sha(v), "size": len(v)})
    lineage = {
        "original_hash_manifest_sha256": HASHES,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
        "final_evidence_commit": FINAL,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.civil_coupled_lining_research/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "All 20 genuine original 3D triangular surfaces, graph adjacency and 12-depth-cell thermal columns; no plant CAD",
            "publication_blockers": [],
        },
    )
    metrics = {
        f"locked/{k}_{o}": v
        for k in ("scaled_rmse", "ridge_scaled_rmse", "coverage")
        for o, v in zip(OUTPUTS, r[k], strict=True)
    }
    metrics["locked/local_energy"] = r["local_energy"]
    metrics.update(
        {
            f"locked/global_energy_{i}": v
            for i, v in zip(r["groups"]["locked"], r["global_energy"], strict=True)
        }
    )
    title = "Civil stepped shaft laterally coupled local lining-column pointwise surrogate"
    tr = TrustReport(
        [
            checagem_booleana(
                "original numerical convergence and surrogate gates", False, critica=True
            ),
            checagem_booleana("physical lining qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original archive, no retraining; local synthetic thermal research.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, IUNITS, strict=True)],
        "outputs": [{"name": k, "unit": u} for k, u in zip(OUTPUTS, OUNITS, strict=True)],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT, surface lateral sensitivity 10.0259% exceeds 5%; original failed numerical and surrogate checks retained.",
            "Prescribed illustrative recession and local thermal columns, not full vessel solid CAD, material lifetime, chemistry or plant qualification.",
            "Dev-only empirical uncertainty from four independent groups; correlated cells.",
        ],
        "architecture": "18–48–48–6 GELU MLP with external float64 training-only normalization",
        "architecture_config": {"layers": [18, 48, 48, 6]},
        "training_config": {"epochs": 80, "seed": 15117},
        "cost": {"trainable_parameters": 3558},
        "validation_metrics": metrics,
        "reference_source": "Original 20 native synthetic numerical configurations, 12/4/4 groups",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original laterally coupled multilayer FV",
            "seed": 15117,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + HASHES,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "research", "civil-thermal"],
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
        "adapter": "external_civil_coupled_lining_research",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "civil-thermal"],
        "guard_metrics": list(metrics),
        "card_tolerance": 1e-5,
        "trust_decision": "REJECT",
        "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "model",
        "files": specs(mdir),
    }
    units = dict(zip(INPUTS + OUTPUTS, IUNITS + OUNITS, strict=True))
    units["area_m2"] = "m^2"
    data = {
        **common,
        "title": title + " reference data",
        "description": "All original 16,320 cell rows, 20 native triangular surfaces, adjacency, numerical fields and convergence evidence.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT with failed surface convergence; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-thermal"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint configuration groups 12/4/4",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original input, output, grouping, area or cell index",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, HASHES, r["surface_lateral_sensitivity"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
