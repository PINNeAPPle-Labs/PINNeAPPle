"""Stage exact original reduced civilian conjugate thermal numerical study."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_conjugate_channel_reference"
DATASET = NAME + "_data"
SOURCE = "78941b3547b01914430bf733e6f50a7e80e436a6"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3985"
CP = "783a7c7e32c55f7a078bfc93c24ff0e6bdcf550011bc9cecd69ab1524490352d"
DATA = "92cd108205d422de0043356eaed6b31e12b3bf6bb74a0e778e4e9a316e3e9b04"
INPUTS = [
    "normalized_x",
    "length",
    "capacity_rate",
    "exchange",
    "axial_conductance",
    "heater_per_length",
    "variation",
]
OUTPUTS = ["wall", "fluid"]
UNITS = ["1", "m", "W/K", "W/(m*K)", "W*m/K", "W/m", "1"]


def stage(compact, raw, original_study, out):
    import torch
    from torch import nn

    src = read_zip(compact)
    cp = src["model.pt"]
    data = src["dataset.npz"]
    d = arrays(data)
    r = json.loads(src["report.json"])
    assert sha(cp) == CP and data == raw.read_bytes() and sha(data) == DATA
    assert r["decision"] == "REJECT" and r["hashes"] == {"model.pt": CP, "dataset.npz": DATA}
    assert d["native"].shape == (20, 64, 2) and r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    x = np.stack(
        [
            np.column_stack([a / q[0], np.broadcast_to(q, (64, 6))])
            for a, q in zip(d["centers"], d["params"], strict=True)
        ]
    )
    y = d["native"]
    tx = x[:12].reshape(-1, 7)
    ty = y[:12].reshape(-1, 2)
    norm = {
        "xm": tx.mean(0),
        "xs": np.maximum(tx.std(0), 1e-8),
        "ym": ty.mean(0),
        "ys": np.maximum(ty.std(0), 1e-8),
    }
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    for k, v in norm.items():
        np.testing.assert_array_equal(state[k], v)
    net = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))
    net.load_state_dict(state["state_dict"], strict=True)
    with torch.no_grad():
        p = (
            net(torch.as_tensor((x - norm["xm"]) / norm["xs"], dtype=torch.float32)).numpy()
            * norm["ys"]
            + norm["ym"]
        )
    radius = np.quantile(abs(p[12:16] - y[12:16]), 0.9, axis=(0, 1)).tolist()
    original = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(original["native"], y[16:])
    np.testing.assert_allclose(p[16:], original["model"], rtol=1e-10, atol=1e-10)
    assert src["study.json"] == original_study.read_bytes()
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
            "wall": y[ids, :, 0].ravel(),
            "fluid": y[ids, :, 1].ravel(),
            "exact_wall": d["exact"][ids, :, 0].ravel(),
            "exact_fluid": d["exact"][ids, :, 1].ravel(),
            "configuration_id": np.repeat(ids, 64),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(q),
            "description": "Original distinct reduced axial thermal configurations",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_conjugate_channel_research",
            "validation_radius": radius,
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("dataset.npz", "predictions.npz", "report.json", "study.json", "channel.png"):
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
            "schema": "pinneapple.civil_conjugate_channel_research/1",
            "members": members,
            "source_pr": PR,
            **lineage,
            "source_archive_sha256": sha(compact.read_bytes()),
            "geometry": "Actual reduced axial FV centers and faces, no CAD",
            "publication_blockers": [],
        },
    )
    metrics = {
        f"locked/{k}_{o}": v
        for k, vs in r["errors_K"].items()
        for o, v in zip(OUTPUTS, vs, strict=True)
    }
    metrics.update({f"locked/coverage_{o}": v for o, v in zip(OUTPUTS, r["coverage"], strict=True)})
    metrics["locked/model_max_global_balance"] = r["model_max_global_balance"]
    title = "Original reduced civil staggered axial conjugate heat reference"
    tr = TrustReport(
        [
            checagem_booleana("original surrogate global heat gate", False, critica=True),
            checagem_booleana("physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original reduced mathematical checkpoint; no refitting.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, UNITS, strict=True)],
        "outputs": [{"name": k, "unit": "K"} for k in OUTPUTS],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: predicted global heat error 20.481%; wall accuracy loses ridge.",
            "Prescribed reduced axial coupling only, no CFD, 3D geometry, CAD, pressure loss or experimental qualification.",
        ],
        "architecture": "7–64–64–2 GELU MLP with training-only scalers",
        "architecture_config": {"layers": [7, 64, 64, 2]},
        "training_config": {"epochs": 80, "seed": 23817},
        "cost": {"trainable_parameters": 4802},
        "validation_metrics": metrics,
        "reference_source": "Original 20 reduced axial FV configurations, independent BVP and train-only ridge",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original reduced finite-volume thermal numerical reference",
            "seed": 23817,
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
        "adapter": "external_conjugate_channel_research",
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
        "description": "Original 20 configurations of staggered axial 64 cell finite-volume thermal coupling, exact BVP and native flux/energy fields.",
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
        "split_rule": "Original disjoint 12/4/4 configurations",
        "columns": {
            k: {
                "unit": dict(zip(INPUTS, UNITS, strict=True)).get(
                    k, "K" if k in OUTPUTS + ["exact_wall", "exact_fluid"] else "1"
                ),
                "dtype": str(v.dtype),
                "description": "Original thermal parameter, coordinate, numerical output or group",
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
    for k in ("compact", "raw", "original_study", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.original_study, a.out)
