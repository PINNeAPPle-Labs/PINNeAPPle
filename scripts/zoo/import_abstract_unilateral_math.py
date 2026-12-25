"""Stage original abstract dimensionless variational-inequality study."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_abstract_unilateral_variation"
DATASET = NAME + "_data"
SOURCE = "aac88accb4b5d3175f7659174ab7a5996c267beb"
FINAL = "0e914040dd53f90967071ae42905a45d7eff65c9"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3972"
CP = "24d51c55847074f553d657f558603673c6333c19a57fd68102ef3e980a869307"
DATA = "01ef8ea2f7855bc2cda59cac641e6ac04fed1b68e175a1be87e105efe229875e"
INPUTS = ["x", "function_index"] + [f"parameter_{i}" for i in range(5)]


def stage(compact, raw, out):
    import torch

    src = read_zip(compact)
    cp = src["model.pt"]
    data = src["dataset.npz"]
    assert sha(cp) == CP and data == raw.read_bytes() and sha(data) == DATA
    d = arrays(data)
    r = json.loads(src["report.json"])
    p = arrays(src["predictions.npz"])
    assert r["decision"] == "REJECT" and r["hashes"] == {"model.pt": CP, "dataset.npz": DATA}
    assert d["field"].shape == (20, 2, 129) and r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    x = np.stack(
        [
            np.column_stack(
                [np.tile(d["x"], 2), np.repeat([0, 1], 129), np.broadcast_to(q, (258, 5))]
            )
            for q in d["params"]
        ]
    )
    y = d["field"].reshape(20, 258, 1)
    tx = x[:12].reshape(-1, 7)
    ty = y[:12].reshape(-1, 1)
    norm = {
        "xm": tx.mean(0),
        "xs": np.maximum(tx.std(0), 1e-8),
        "ym": ty.mean(0),
        "ys": np.maximum(ty.std(0), 1e-8),
    }
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    for k, v in norm.items():
        np.testing.assert_array_equal(state[k], v)
    np.testing.assert_array_equal(p["native"], d["field"][16:])
    np.testing.assert_array_equal(p["exact"], d["exact"][16:])
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["groups"].items():
        q = x[ids].reshape(-1, 7)
        cols = {
            **{k: q[:, j] for j, k in enumerate(INPUTS)},
            "u": y[ids].ravel(),
            "analytic_u": d["exact"][ids].ravel(),
            "configuration_id": np.repeat(ids, 258),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(q),
            "description": "Original independent dimensionless mathematical configurations",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_unilateral_math_research",
            "validation_radius": r["radius"],
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("dataset.npz", "predictions.npz", "report.json", "study.json", "abstract.png"):
            b = src[k]
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    lineage = {
        "original_dataset_sha256": DATA,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
        "final_evidence_commit": FINAL,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.abstract_unilateral_research/1",
            "members": members,
            "source_pr": PR,
            **lineage,
            "source_archive_sha256": sha(compact.read_bytes()),
            "geometry": "Dimensionless P1 grid, no physical CAD or device",
            "publication_blockers": [],
        },
    )
    metrics = {f"locked/{k}_rmse": v for k, v in r["errors"].items()}
    metrics.update(
        {
            "locked/coverage": r["coverage"],
            "locked/radius": r["radius"],
            "locked/minimum_slack": next(
                g["value"] for g in r["gates"] if g["check_id"] == "constraint"
            ),
            "locked/fixed_boundary_max": next(
                g["value"] for g in r["gates"] if g["check_id"] == "fixed_boundary"
            ),
        }
    )
    title = "Original abstract unilateral quadratic variational inequality model"
    tr = TrustReport(
        [
            checagem_booleana("original constraint and boundary gates", False, critica=True),
            checagem_booleana("physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original abstract dimensionless checkpoint; inference only.",
        "inputs": [{"name": k, "unit": "1"} for k in INPUTS],
        "outputs": [{"name": "u", "unit": "1"}],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: analytic baseline, mathematical inequality, fixed boundary and empirical coverage fail.",
            "Pure dimensionless mathematical functions, no device or equivalence to an applied original preset.",
        ],
        "architecture": "7–64–64–1 GELU MLP with training-only scalers",
        "architecture_config": {"layers": [7, 64, 64, 1]},
        "training_config": {"epochs": 80, "seed": 16117},
        "cost": {"trainable_parameters": 4737},
        "validation_metrics": metrics,
        "reference_source": "Original grouped P1 numerical and independent analytical functions",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original abstract unilateral P1 numerical reference",
            "seed": 16117,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "mathematical"],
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
        "adapter": "external_unilateral_math_research",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "mathematical"],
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
        "description": "20 actual synthetic mathematical P1 configurations with 129 dimensionless nodes and native and exact analytical fields; original KKT, multiplier, energy and slack arrays retained.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint 12/4/4 mathematical configurations",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original mathematical coordinate, coefficient, output or group",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.out)
