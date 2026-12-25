"""Stage original low-load civilian CCX coupon model and raw numerical evidence."""

import argparse
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_static_inclined_coupon_contact"
DATASET = NAME + "_data"
SOURCE = "2c5f6cd0e2771b5c0ad1058201a62922d6a0b49b"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3976"
CP = "fb26eb0770d8d71b1464ba98bcf17d367e811560e39b8a57ad27c3fa95772093"
DATA = "36dd405413e9b7f9e2e4674a03f4c589f705d074e6ec453db3266653acea27c9"
INPUTS = [
    "side_mm",
    "base_height_mm",
    "block_height_mm",
    "vertical_load_N",
    "friction",
    "angle_deg",
    "x_over_side",
    "z_over_side",
]
OUTPUTS = ["pressure_over_nominal", "shear_magnitude_over_nominal"]
UNITS = ["mm", "mm", "mm", "N", "1", "deg", "1", "1"]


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
    assert r["status"] == "REJECT" and d["x"].shape == (20, 49, 8) and d["y"].shape == (20, 49, 2)
    assert r["split"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    with zipfile.ZipFile(native) as z:
        assert z.read("campaign/dataset.npz") == src["dataset.npz"]
        reference = {}
        paths = {}
        original = {}
        for i in range(20):
            k = f"campaign/case_{i:02}/interface.npz"
            a = arrays(z.read(k))
            np.testing.assert_array_equal(a["x"], d["x"][i])
            np.testing.assert_array_equal(a["y"], d["y"][i])
            assert a["coords_mm"].shape == (49, 3) and len(np.unique(a["node_ids"])) == 49
            reference[i] = a
            j = json.loads(z.read(f"campaign/case_{i:02}/native.json"))
            assert (
                j["solver"]["version"] == "2.20"
                and j["ok"]
                and all(c["outcome"] == "pass" for c in j["checks"])
            )
        for n in z.namelist():
            p = PurePosixPath(n)
            if n.endswith("/") or not (
                p.parts[0] == "campaign"
                and len(p.parts) == 3
                or p.parts[0].startswith("pilot")
                and len(p.parts) == 2
            ):
                continue
            if ".." in p.parts or p.is_absolute():
                raise ValueError("unsafe original archive member")
            b = z.read(n)
            if not b:
                continue
            original[n] = sha(b)
            if n.endswith("/native.json"):
                j = json.loads(b)
                binary = j["solver"]["binary"]
                if binary.startswith("/"):
                    j["solver"]["binary"] = "ccx"
                    b = (json.dumps(j, indent=2, ensure_ascii=False) + "\n").encode()
                    paths[n] = {
                        "original_sha256": original[n],
                        "distributed_sha256": sha(b),
                        "transformation": "solver.binary only: private executable path replaced with basename ccx; JSON reserialized",
                    }
            assert not any(t in b for t in BAD)
            reference[n] = b
    state = torch.load(io.BytesIO(cp), map_location="cpu", weights_only=True)
    x = d["x"][:12].reshape(-1, 8)
    np.testing.assert_array_equal(state["mean"], x.mean(0))
    np.testing.assert_array_equal(state["scale"], x.std(0).clip(1e-8))
    pred = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(
        pred["baseline"], np.broadcast_to(d["y"][:12].mean(0), d["y"].shape)
    )
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["split"].items():
        x = d["x"][ids].reshape(-1, 8)
        y = d["y"][ids].reshape(-1, 2)
        cols = {
            **{k: x[:, j] for j, k in enumerate(INPUTS)},
            **{k: y[:, j] for j, k in enumerate(OUTPUTS)},
            "configuration_id": np.repeat(ids, 49),
            "node_ids": np.concatenate([reference[i]["node_ids"] for i in ids]),
            "coords_mm": np.concatenate([reference[i]["coords_mm"] for i in ids]),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(x),
            "description": "Original disjoint civil synthetic coupon design groups",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_planar_coupon_research",
            "seed": 16617,
            "nodes_per_case": 49,
            "friction_index": 4,
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    evidence = {k: v for k, v in reference.items() if isinstance(k, str)}
    for k in (
        "dataset.npz",
        "report.json",
        "predictions.npz",
        "plan.json",
        "study.json",
        "contact.png",
    ):
        evidence[k] = src[k]
    evidence["native_redaction_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": original,
                "modified_members": paths,
                "omitted": "empty native files only; source run.py already pinned in repo",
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
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    lineage = {
        "original_dataset_sha256": DATA,
        "original_checkpoint_sha256": CP,
        "source_commit": SOURCE,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.civil_planar_coupon/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Original interface node coordinates and native CalculiX INP meshes/FRD fields for 20 design and 4 refinement configurations; no CAD solid",
            "publication_blockers": [],
            "redaction": "24 original native JSON executable paths only, original/distributed hashes separately recorded",
        },
    )
    metrics = {
        f"{role}/{k}_{j}": v
        for role, u in r["metrics"].items()
        for k, m in u.items()
        for j, v in m.items()
    }
    for k in (
        "nonnegative_traction",
        "coulomb_cone_absolute",
        "native_nodal_integral",
        "prediction_nodal_integral",
    ):
        metrics[f"locked/{k}"] = next(g["value"] for g in r["gates"] if g["check_id"] == k)
    title = "Original low-load civil stationary inclined coupon contact surface surrogate"
    tr = TrustReport(
        [
            checagem_booleana(
                "original surface surrogate accuracy and baseline", False, critica=True
            ),
            checagem_booleana("physical coupon qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original research archive, no refitting.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, UNITS, strict=True)],
        "outputs": [{"name": k, "unit": "1"} for k in OUTPUTS],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: both locked pressure and shear worse than original train-only mean nodal field (not ridge); mesh peak-pressure sensitivity 5.85% exceeds 5%.",
            "Surface-only output not full-body stress/support reaction equilibrium, not physical coupon qualification.",
        ],
        "architecture": "8–64–64–2 GELU MLP, train-only input scaling",
        "architecture_config": {"layers": [8, 64, 64, 2]},
        "training_config": {"epochs": 80, "seed": 16617},
        "cost": {"trainable_parameters": 4866},
        "validation_metrics": metrics,
        "reference_source": "Actual CalculiX 2.20 low-load civilian synthetic stationary inclined coupon configurations and original train-only mean field comparator",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "CalculiX 2.20",
            "seed": 16617,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "civil-contact"],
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
        "adapter": "external_civil_planar_coupon_research",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "civil-contact"],
        "guard_metrics": list(metrics),
        "card_tolerance": 1e-5,
        "trust_decision": "REJECT",
        "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "model",
        "files": specs(mdir),
    }
    units = dict(zip(INPUTS, UNITS, strict=True))
    units["coords_mm"] = "mm"
    data = {
        **common,
        "title": title + " reference data",
        "description": "980 original native contact nodal rows, interface coordinates, native original INP/FRD/DAT/STA and logs, 20 synthetic configurations and 4 mesh levels; original private executable paths redacted only from native JSON metadata with separate hashes.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-contact"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint 12/4/4 design configurations",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original feature, normalized traction, design group or native identification/coordinate",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, len(paths), len(original))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
