"""Stage exact original civil converter dataset and rejected pointwise surrogate."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_converter_lining_pointwise"
DATASET = NAME + "_data"
SOURCE = "e2b12c56c62a82632eb2b402cdbbf5741b7e4e4c"
NATIVE = "30d7f49309c2d0fd3eeaf51ede039f922b837984"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3967"
CP = "e653563f08ee17f7d22666840a8dab0fb637ac5ea1945b1a0e81a11cfe6bfa6c"
HASHES = "7fd053626f205567705ad27ace03ceaab9bee2df0d75a5a0785d4b32368bb6c6"
INPUTS = (
    ["center_x_m", "center_y_m", "center_z_m", "lining_thickness_m"]
    + [f"zone_{i}" for i in range(6)]
    + [
        "radial_scale",
        "axial_scale",
        "thickness_scale",
        "prescribed_hot_K",
        "prescribed_recession_m",
        "phase_rad",
    ]
)
IUNITS = ["m"] * 4 + ["1"] * 9 + ["K", "m", "rad"]
OUTPUTS = ["wear_m", "outer_rise_K", "stored_J_m2", "heat_in_J_m2", "heat_out_J_m2"]
OUNITS = ["m", "K", "J/m^2", "J/m^2", "J/m^2"]


def features(d):
    n = len(d["area"])
    x = np.column_stack(
        [
            d["centers"],
            d["thickness"],
            np.eye(6)[d["zone"]],
            np.broadcast_to(d["parameters"], (n, 6)),
        ]
    )
    y = np.column_stack(
        [d["wear"], d["temperature"][:, -1] - 300, d["stored"], d["heat_in"], d["heat_out"]]
    )
    return x, y


def stage(compact, native, model, failed, out):
    import torch

    src = read_zip(compact)
    raw = read_zip(native)
    bad = read_zip(failed)
    cp = src["model.pt"]
    assert cp == model.read_bytes() and sha(cp) == CP
    hashes = json.loads(src["hashes.json"])
    assert sha(src["hashes.json"]) == HASHES and src["hashes.json"] == raw["hashes.json"]
    r = json.loads(src["report.json"])
    assert (
        r["native_hashes"] == hashes and r["checkpoint_sha256"] == CP and r["decision"] == "REJECT"
    )
    assert r["groups"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    points = []
    max_res = 0.0
    for i in range(20):
        key = f"native_{i:02}.npz"
        assert sha(raw[key]) == hashes[key]
        d = arrays(raw[key])
        assert (
            d["vertices"].shape == (12240, 3)
            and d["faces"].shape == (6120, 3)
            and d["temperature"].shape == (3060, 12)
        )
        assert d["faces"].min() >= 0 and d["faces"].max() < 12240
        max_res = max(max_res, float(d["residual"].max()))
        points.append(features(d))
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    assert set(state) == {
        "xm",
        "xs",
        "ym",
        "ys",
        "net.0.weight",
        "net.0.bias",
        "net.2.weight",
        "net.2.bias",
        "net.4.weight",
        "net.4.bias",
    }
    tx = np.concatenate([points[i][0][::4] for i in range(12)])
    ty = np.concatenate([points[i][1][::4] for i in range(12)])
    for k, v in (
        ("xm", tx.mean(0)),
        ("xs", np.maximum(tx.std(0), 1e-10)),
        ("ym", ty.mean(0)),
        ("ys", np.maximum(ty.std(0), 1e-10)),
    ):
        np.testing.assert_array_equal(state[k].numpy(), v.astype(np.float32))
    # Retain original native failure and original failure hash manifest, no private path/log publication.
    failure = arrays(bad["failed_train06.npz"])
    assert float(failure["residual"].max()) > 1e-9 or float(failure["max_step_residual"]) > 1e-9
    failed_meta = {
        "original_archive_sha256": sha(failed.read_bytes()),
        "original_member_hashes": {k: sha(v) for k, v in bad.items()},
        "failure": "native energy failed before fitting; same preassigned group retained in repaired study, no failed data as labels",
        "failed_case_id": 6,
        "original_residual_max": float(failure["residual"].max()),
        "original_max_step_residual": float(failure["max_step_residual"]),
        "logs_omitted": "original private paths",
        "failed_asset": "failed_train06.npz",
    }
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    splits = {}
    normal = {}
    for role, ids in r["groups"].items():
        x = np.concatenate([points[i][0] for i in ids])
        y = np.concatenate([points[i][1] for i in ids])
        cols = {
            **{k: x[:, j] for j, k in enumerate(INPUTS)},
            **{k: y[:, j] for j, k in enumerate(OUTPUTS)},
            "configuration_id": np.repeat(ids, 3060),
            "cell_id": np.tile(np.arange(3060), len(ids)),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {"n": len(x), "description": "All original cells of disjoint design groups"}
        assert len(x) == r["metrics"][role]["native_cells"]
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    pred = arrays(src["locked_predictions.npz"])
    radius = pred["radius"]
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_pointwise_research",
            "stride": 4,
            "energy_indices": [2, 3, 4],
            "validation_radius": radius.tolist(),
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    evidence = {k: v for k, v in raw.items() if k.startswith("native_") and k.endswith(".npz")}
    for k in (
        "hashes.json",
        "study.json",
        "parameters.json",
        "report.json",
        "locked_predictions.npz",
        "vessel.png",
    ):
        evidence[k] = src[k]
    evidence["failed_train06.npz"] = bad["failed_train06.npz"]
    evidence["failure_provenance.json"] = (json.dumps(failed_meta, indent=2) + "\n").encode()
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
        "native_source_commit": NATIVE,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.civil_pointwise_research/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "All 20 genuine original 3D triangular surfaces; actual local 12-depth-cell thermal axes and fields, no CAD",
            "publication_blockers": [],
            "failure_provenance": "failed_train06.npz and failure_provenance.json; original full failed archive retained privately",
        },
    )
    metrics = {}
    for role, m in r["metrics"].items():
        for key in ("model_scaled_rmse", "ridge_scaled_rmse", "model_rmse"):
            metrics.update({f"{role}/{key}_{o}": v for o, v in zip(OUTPUTS, m[key], strict=True)})
    metrics.update({f"locked/coverage_{o}": v for o, v in zip(OUTPUTS, r["coverage"], strict=True)})
    metrics["locked/surrogate_max_energy_residual"] = r["surrogate_max_energy_residual"]
    title = "Indicative civil converter lining local thermal-column pointwise surrogate"
    tr = TrustReport(
        [
            checagem_booleana("original locked regression and balance gates", False, critica=True),
            checagem_booleana("physical wear qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original archive, no retraining; local research model.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, IUNITS, strict=True)],
        "outputs": [{"name": k, "unit": u} for k, u in zip(OUTPUTS, OUNITS, strict=True)],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: ridge beats all five targets, negative predictions, surrogate energy error exceeds 2%.",
            "Prescribed synthetic recession and separate local planar columns, not full plant heat transfer, wear physics, chemistry, plant safety or life prediction.",
            "Empirical dev-only intervals, correlated cells, no coverage guarantee.",
        ],
        "architecture": "16–64–64–5 GELU MLP, original train-only normalizers",
        "architecture_config": {"layers": [16, 64, 64, 5]},
        "training_config": {"epochs": 80, "seed": 14817, "train_stride": 4},
        "cost": {"trainable_parameters": 5573},
        "validation_metrics": metrics,
        "reference_source": "Original 20 synthetic numerical configurations, original 12/4/4 groups",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "Original local multilayer FV",
            "seed": 14817,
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
        "adapter": "external_civil_pointwise_research",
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
    data = {
        **common,
        "title": title + " reference data",
        "description": "All original 61,200 cell rows and all 20 original triangular surface meshes and fields via checksummed evidence members; original failed sample separately recorded.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-thermal"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint configuration groups 12/4/4; training normalizers sampled every fourth cell in training groups only",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original data input, output, grouping or cell index",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, HASHES, max_res, failed_meta["original_residual_max"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "model", "failed", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.model, a.failed, a.out)
