"""Stage exact original reduced dimensionless passive dye numerical study."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_passive_dye_reference"
DATASET = NAME + "_data"
SOURCE = "4c772c108790200932bdfc1f07100b41dc30cf67"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3977"
CP = "4166549833e8e956900db14540cdd15a371fe4c8e62cbe8981b92bbab8535bc8"
DATA = "bb96f18af52c4b167b16898624fcb2c482a64deebe7e7e6bc2f4b083a223dd9e"
INPUTS = ["x", "y", "prescribed_amplitude", "diffusivity", "frequency", "initial_mix_fraction"]


def stage(compact, raw, model, out):
    import torch
    from torch import nn

    src = read_zip(compact)
    cp = src["model.pt"]
    data = src["dataset.npz"]
    d = arrays(data)
    r = json.loads(src["report.json"])
    assert (
        cp == model.read_bytes()
        and sha(cp) == CP
        and data == raw.read_bytes()
        and sha(data) == DATA
    )
    assert r["decision"] == "REJECT" and r["hashes"] == {"model.pt": CP, "dataset.npz": DATA}
    assert d["field"].shape == (20, 32, 32) and r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    X, Y = np.meshgrid(d["x"], d["x"], indexing="ij")
    x = np.stack(
        [
            np.column_stack([X.ravel(), Y.ravel(), np.broadcast_to(q, (1024, 4))])
            for q in d["params"]
        ]
    )
    y = d["field"].reshape(20, 1024, 1)
    tx = x[:12, ::4].reshape(-1, 6)
    ty = y[:12, ::4].reshape(-1, 1)
    norm = {
        "xm": tx.mean(0),
        "xs": np.maximum(tx.std(0), 1e-8),
        "ym": ty.mean(0),
        "ys": np.maximum(ty.std(0), 1e-8),
    }
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    for k, v in norm.items():
        np.testing.assert_array_equal(state[k], v)
    net = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    net.load_state_dict(state["state_dict"], strict=True)
    with torch.no_grad():
        p = (
            net(torch.as_tensor((x - norm["xm"]) / norm["xs"], dtype=torch.float32)).numpy()
            * norm["ys"]
            + norm["ym"]
        ).reshape(d["field"].shape)
    radius = float(np.quantile(abs(p[12:16] - d["field"][12:16]), 0.9))
    original = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(original["native"], d["field"][16:])
    np.testing.assert_allclose(p[16:], original["model"], rtol=1e-10, atol=1e-10)
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["groups"].items():
        q = x[ids].reshape(-1, 6)
        cols = {
            **{k: q[:, j] for j, k in enumerate(INPUTS)},
            "u": y[ids].ravel(),
            "no_stir_u": d["no_stir"][ids].ravel(),
            "initial_u": d["initial"][ids].ravel(),
            "configuration_id": np.repeat(ids, 1024),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(q),
            "description": "Original distinct paired recirculation and no-stir mathematical configurations",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_passive_dye_research",
            "validation_radius": radius,
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("dataset.npz", "predictions.npz", "report.json", "study.json", "scalar.png"):
            b = src[k]
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    lineage = {
        "original_dataset_sha256": DATA,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.abstract_passive_dye_research/1",
            "members": members,
            "source_pr": PR,
            **lineage,
            "source_archive_sha256": sha(compact.read_bytes()),
            "geometry": "Actual abstract 32x32 grid, no physical mixer CAD",
            "publication_blockers": [],
        },
    )
    metrics = {f"locked/{k}_rmse": v for k, v in r["errors"].items()}
    metrics.update({"locked/coverage": r["coverage"], "locked/mass": r["mass"]})
    title = "Original reduced passive-dye mathematical square-cell recirculation reference"
    tr = TrustReport(
        [
            checagem_booleana("original surrogate scalar mass gate", False, critica=True),
            checagem_booleana("physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original reduced mathematical checkpoint; no refitting.",
        "inputs": [{"name": k, "unit": "1"} for k in INPUTS],
        "outputs": [{"name": "u", "unit": "1"}],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: predicted scalar mass error 0.02071 exceeds 0.001; mixing spatial sensitivity not converged.",
            "Prescribed abstract velocity only, no solved momentum, native 3D mixer, CAD, pressure loss or experimental qualification.",
        ],
        "architecture": "6–64–64–1 GELU MLP with training-only scalers",
        "architecture_config": {"layers": [6, 64, 64, 1]},
        "training_config": {"epochs": 80, "seed": 22117},
        "cost": {"trainable_parameters": 4673},
        "validation_metrics": metrics,
        "reference_source": "Original 20 paired synthetic 32x32 abstract passive scalar configurations and train-only ridge",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original reduced finite-volume passive scalar numerical reference",
            "seed": 22117,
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
        "adapter": "external_passive_dye_research",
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
        "description": "Original 20 paired recirculation/no-stir numerical scalar configurations (40 actual numerical runs), 32×32 abstract grid, original initial/final fields and numerical mix/sensitivity metrics.",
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
        "split_rule": "Original disjoint 12/4/4 configurations, training sampled every fourth cell",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original scalar parameter, coordinate, numerical output or group",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, radius)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw", "model", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.model, a.out)
