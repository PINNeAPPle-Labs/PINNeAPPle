"""Stage exact original grouped mathematical symbolic-heat study."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_symbolic_heat_grouped"
DATASET = NAME + "_data"
SOURCE = "d4e1c32d5e3a622e37e5b12d41cd5e3a05cdf89b"
FINAL = "20b7169491a795257570bc1af0d59609f81df6c3"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3964"
CP = "eda298906e7505b3aa9f1c9920ea191875c7c5517cea705c94acf35950e0f9a2"
DATA = "65ed846c698ede5de9791d747c5af3c13ed35ec2deb3973c82692f6722fcaa94"


def stage(compact, native, out):
    src = read_zip(compact)
    raw = read_zip(native)
    cp = src["model.pt"]
    assert sha(cp) == CP and sha(raw["data.npz"]) == DATA
    for k, v in json.loads(src["sha256.json"]).items():
        assert sha(src.get(k, raw.get(k))) == v
    assert raw["native.json"] == src["native.json"]
    r = json.loads(src["report.json"])
    d = arrays(raw["data.npz"])
    p = arrays(src["locked_predictions.npz"])
    assert r["status"] == "REJECT" and d["fields"].shape == (20, 41, 33, 33)
    assert r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    np.testing.assert_array_equal(p["parameters"], d["parameters"][16:])
    np.testing.assert_array_equal(p["baseline"], d["fields"][:12].mean(0))
    src.update(raw)
    assert all(not any(t in b for t in BAD) for b in src.values())
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["groups"].items():
        n = len(ids)
        rows = {
            "group": np.array(ids),
            "alpha": d["parameters"][ids, 0],
            "a": d["parameters"][ids, 1],
            "x": np.broadcast_to(d["x"], (n, 33)),
            "t": np.broadcast_to(d["t"], (n, 41)),
            "native_u": d["fields"][ids],
        }
        normal.update({f"{role}__{k}": v for k, v in rows.items()})
        splits[role] = {"n": n, "description": "Original disjoint full mathematical configurations"}
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_symbolic_heat_grouped",
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in src.items():
            if k != "model.pt":
                z.writestr(k, b)
                members.append({"name": k, "size": len(b), "sha256": sha(b)})
    lineage = {
        "original_data_sha256": DATA,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
        "final_evidence_commit": FINAL,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.symbolic_heat_research/1",
            "source_pr": PR,
            **lineage,
            "source_archive_sha256": sha(compact.read_bytes()),
            "members": members,
            "geometry": "Original dimensionless grid axes x/y and time; no CAD",
            "publication_blockers": [],
        },
    )
    metrics = {
        f"locked/group{g}_{k}": v
        for g, m in r["metrics"].items()
        for k, v in m.items()
        if k not in ("alpha", "a")
    }
    title = "Original grouped dimensionless symbolic-heat hybrid MLP"
    tr = TrustReport(
        [
            checagem_booleana("original symbolic/discrete residual gates", False, critica=True),
            checagem_booleana("physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original archived hybrid MLP; no refitting.",
        "inputs": [{"name": k, "unit": "1"} for k in ["x", "y", "t", "alpha", "a"]],
        "outputs": [{"name": "u", "unit": "1"}],
        "validity_range": {
            "x": [0, 1],
            "y": [0, 1],
            "t": [0, 0.05],
            "alpha": [0.05, 0.2],
            "a": [-0.25, 0.25],
        },
        "known_limitations": [
            "Original REJECT: symbolic and independent discrete residual gates fail in two locked configurations.",
            "Dimensionless manufactured mathematical data only, no physical validation or engineering qualification.",
        ],
        "architecture": "5–32–32–1 Tanh MLP with hard initial/boundary constraints",
        "architecture_config": {"layers": [5, 32, 32, 1]},
        "training_config": {"epochs": 80, "seed": 12517, "symbolic_residual_weight": 0.05},
        "cost": {"trainable_parameters": 1281},
        "validation_metrics": metrics,
        "reference_source": "Original analytic heat equation and independent CN FDM fields",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original CN FDM and symbolic compiler residual",
            "seed": 12517,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "research", "symbolic"],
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
        "adapter": "external_symbolic_heat_grouped",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "symbolic"],
        "guard_metrics": list(metrics),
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
        "description": "Original CN FDM fields (20×41×33×33) and disjoint configuration splits; exact axes and native evidence.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "symbolic"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original 12/4/4 independent configurations",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original dimensionless parameter, axis, field or group",
            }
            for k, v in rows.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, splits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
