"""Stage exact native civilian bonded-layer thermal/elastic study and original model."""

import argparse
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_bonded_thermal_coupon"
DATASET = NAME + "_data"
SOURCE = "c4cf0374cd290c99f04c9f2aced0075216a5cc92"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3984"
CP = "49dacf8896521fd369300992e8b1eb968ce7610b59a60b47f8c1b3ab80dfc48a"
DATA = "6efd06cadcbca2617ee9238516516aff47300538b44e992db3991adc7e0322d7"
INPUTS = [
    "x_over_L",
    "y_over_W",
    "z_over_h",
    "L_m",
    "W_m",
    "t1_m",
    "t2_m",
    "bottom_rise_K",
    "top_rise_K",
]
OUTPUTS = ["temperature_rise_over_20K", "vertical_displacement_over_0p01L"]
UNITS = ["1", "1", "1", "m", "m", "m", "m", "K", "K"]


def stage(compact, native, out):
    import torch

    src = read_zip(compact)
    cp = src["model.pt"]
    d = arrays(src["dataset.npz"])
    r = json.loads(src["report.json"])
    assert (
        sha(cp) == CP == r["model_sha256"]
        and sha(src["dataset.npz"]) == DATA == r["dataset_sha256"]
    )
    assert r["status"] == "REJECT" and d["x"].shape == (16, 500, 9) and d["y"].shape == (16, 500, 2)
    assert r["split"] == {
        "train": list(range(10)),
        "dev": list(range(10, 13)),
        "locked": list(range(13, 16)),
    }
    evidence = {}
    original = {}
    coords = {}
    with zipfile.ZipFile(native) as z:
        assert z.read("campaign/dataset.npz") == src["dataset.npz"]
        for i in range(16):
            p = f"campaign/case_{i:02}/"
            v = arrays(z.read(p + "fields.npz"))
            np.testing.assert_array_equal(v["x"], d["x"][i])
            np.testing.assert_array_equal(v["y"], d["y"][i])
            assert v["points_m"].shape == (500, 3) and v["connectivity"].shape == (288, 8)
            assert v["stress_Pa"].shape == (500, 6) and v["temperature_K"].shape == (500,)
            coords[i] = v["points_m"]
        for n in z.namelist():
            p = PurePosixPath(n)
            if n.endswith("/") or p.parts[0] != "campaign" or len(p.parts) < 3:
                continue
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe original path")
            b = z.read(n)
            if not b:
                continue
            assert not any(t in b for t in BAD) and not b.startswith(b"\x7fELF")
            original[n] = sha(b)
            evidence[n] = b
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    x = d["x"][:10].reshape(-1, 9)
    np.testing.assert_array_equal(state["mean"], x.mean(0))
    np.testing.assert_array_equal(state["scale"], x.std(0).clip(1e-9))
    pred = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(
        pred["baseline"], np.broadcast_to(d["y"][:10].mean(0), d["y"].shape)
    )
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["split"].items():
        x = d["x"][ids].reshape(-1, 9)
        y = d["y"][ids].reshape(-1, 2)
        cols = {
            **{k: x[:, j] for j, k in enumerate(INPUTS)},
            **{k: y[:, j] for j, k in enumerate(OUTPUTS)},
            "configuration_id": np.repeat(ids, 500),
            "coords_m": np.concatenate([coords[i] for i in ids]),
            "node_index": np.tile(np.arange(500), len(ids)),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(x),
            "description": "Original disjoint civil synthetic bonded-layer coupon groups",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_bonded_thermal_research",
            "seed": 23717,
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    for k in (
        "dataset.npz",
        "report.json",
        "predictions.npz",
        "plan.json",
        "study.json",
        "bonded_layers.png",
    ):
        evidence[k] = src[k]
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": original,
                "omissions": "Empty original files and redundant repo run.py only; all full native field, mesh, decks and logs retained",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    members = []
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    lineage = {
        "original_dataset_sha256": DATA,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.civil_bonded_thermal/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "All 16 original bonded-layer heat/static native meshes and 3 levels, actual mesh coordinates/connectivity/thermal/elastic fields and source decks; no physical CAD.",
            "publication_blockers": [],
        },
    )
    metrics = {
        f"{role}/{k}_{j}": v
        for role, u in r["metrics"].items()
        for k, m in u.items()
        for j, v in m.items()
    }
    for k in ("predicted_root", "predicted_temperature_bounds_K"):
        metrics[f"locked/{k}"] = next(g["value"] for g in r["gates"] if g["check_id"] == k)
    title = "Original low-temperature civil bonded-layer heat and elastic pointwise surrogate"
    tr = TrustReport(
        [
            checagem_booleana("original locked accuracy and boundary gates", False, critica=True),
            checagem_booleana("experimental qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original numerical research model, inference-only.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, UNITS, strict=True)],
        "outputs": [{"name": k, "unit": "1"} for k in OUTPUTS],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT despite beating original training mean on both locked outputs; original accuracy/boundary checks and coarse numerical convergence failures retained.",
            "Temperature and vertical displacement only; no full heat/force equilibrium or physical specimen qualification.",
        ],
        "architecture": "9–64–64–2 GELU MLP, train-only scaling",
        "architecture_config": {"layers": [9, 64, 64, 2]},
        "training_config": {"epochs": 80, "seed": 23717},
        "cost": {"trainable_parameters": 4930},
        "validation_metrics": metrics,
        "reference_source": "Actual CCX 2.20 coupled sequential heat and elastic numerical data, independent native groups and train-only mean pointwise profiles",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "CalculiX 2.20 native heat→elastic",
            "seed": 23717,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "civil-thermal"],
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
        "adapter": "external_civil_bonded_thermal_research",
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
    units = dict(zip(INPUTS, UNITS, strict=True))
    units["coords_m"] = "m"
    data = {
        **common,
        "title": title + " reference data",
        "description": "8000 actual original native nodal sample rows, all 16 real sequential heat/elastic meshes and fields and 3 mesh-level comparisons, original thermal and elastic native decks/logs and geometry coordinates/connectivity.",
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
        "split_rule": "Original disjoint 10/3/3 configurations",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original native sample, node index or numerical coordinate",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, len(original))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
