"""Stage original low-load civil 3D elastic coupon model and compact mesh/query evidence."""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

NAME = "campaign_civil_3d_elastic_plate_coupon"
DATASET = NAME + "_data"
SOURCE = "2219a8c5d846f2125894890739768c90d49171ca"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3980"
CP = "95ec9abf3d64c1e53a585070e0b7e6ae9f7fefc68d130fcd48770422a8e89600"
DATA = "5c9c88c5a4b874a85c804669d41dbbd6f7db55b9fa4a05641ead9048eb9fb6f1"
INPUTS = ["x_over_L", "y_over_W", "z_over_t", "L_m", "W_m", "t_m", "hole_d_m", "traction_Pa"]
OUTPUTS = ["axial_stress_over_traction", "axial_displacement_over_nominal"]
UNITS = ["1", "1", "1", "m", "m", "m", "m", "Pa"]


def stage(compact, raw_a, raw_b, mesh, out):
    import torch

    src = read_zip(compact)
    cp = src["model.pt"]
    d = arrays(src["dataset.npz"])
    r = json.loads(src["report.json"])
    assert (
        sha(cp) == CP == r["model_sha256"]
        and sha(src["dataset.npz"]) == DATA == r["dataset_sha256"]
    )
    assert r["status"] == "REJECT" and d["x"].shape == (16, 512, 8) and d["y"].shape == (16, 512, 2)
    assert r["split"] == {
        "train": list(range(10)),
        "dev": list(range(10, 13)),
        "locked": list(range(13, 16)),
    }
    original = {}
    evidence = {}
    derivatives = {}
    redacted = {}
    query = {}
    native_cases = set()
    mesh_levels = set()
    for archive in (raw_a, raw_b, mesh):
        with zipfile.ZipFile(archive) as z:
            for path in z.namelist():
                p = PurePosixPath(path)
                if path.endswith("/") or p.parts[0] != "campaign" or len(p.parts) < 3:
                    continue
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("unsafe archive entry")
                b = z.read(path)
                if not b:
                    continue
                if path in original:
                    assert original[path] == sha(b)
                    continue
                original[path] = sha(b)
                if p.name == "fields.npz":
                    v = arrays(b)
                    case = p.parts[1]
                    assert (
                        v["points_m"].ndim == 2
                        and v["points_m"].shape[1] == 3
                        and v["connectivity"].shape[1] == 10
                    )
                    idx = v["query_node_indices"]
                    assert idx.shape == (512,) and idx.min() >= 0 and idx.max() < len(v["points_m"])
                    if case.startswith("case_"):
                        i = int(case[-2:])
                        np.testing.assert_array_equal(v["x"], d["x"][i])
                        np.testing.assert_array_equal(v["y"], d["y"][i])
                        query[i] = (v["points_m"][idx], idx)
                        native_cases.add(i)
                    elif case.startswith("mesh_"):
                        mesh_levels.add(int(case[-1:]))
                    else:
                        raise ValueError("unexpected native case")
                    buf = io.BytesIO()
                    np.savez_compressed(
                        buf,
                        points_m=v["points_m"],
                        connectivity=v["connectivity"],
                        query_node_indices=idx,
                        query_points_m=v["points_m"][idx],
                        query_stress_Pa=v["stress_Pa"][idx],
                        query_displacement_m=v["displacement_m"][idx],
                        query_strain=v["strain"][idx],
                        query_reaction_N=v["reaction_N"][idx],
                        x=v["x"],
                        y=v["y"],
                    )
                    target = str(p.parent / "mesh_query.npz")
                    evidence[target] = buf.getvalue()
                    derivatives[target] = {
                        "source": path,
                        "original_sha256": original[path],
                        "distributed_sha256": sha(evidence[target]),
                        "transformation": "Exact original all mesh nodes/C3D10 connectivity plus native query indices, fields and coordinates; no geometry reconstruction, full original stress/strain/reaction arrays omitted for compact transfer",
                    }
                    if case in {"case_13", "mesh_2"}:
                        evidence[path] = b
                elif p.name in {
                    "part.geo",
                    "metrics.json",
                    "config.json",
                    "gmsh.log",
                    "ccx.log",
                    "job.sta",
                    "job.cvg",
                }:
                    if b"/workspace/" in b or b"/home/agent/" in b:
                        assert p.name.endswith(".log")
                        b = re.sub(
                            rb"/(?:workspace|home/agent)/[^\s\'\"]+",
                            lambda m: b"<redacted-path>/" + m.group(0).rsplit(b"/", 1)[-1],
                            b,
                        )
                        redacted[path] = {
                            "original_sha256": original[path],
                            "distributed_sha256": sha(b),
                            "transformation": "private execution path only",
                        }
                    assert not any(t in b for t in BAD)
                    evidence[path] = b
    assert native_cases == set(range(16)) and mesh_levels == {0, 1, 2}
    assert len(query) == 16
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    x = d["x"][:10].reshape(-1, 8)
    np.testing.assert_array_equal(state["mean"], x.mean(0))
    np.testing.assert_array_equal(state["scale"], x.std(0).clip(1e-9))
    pred = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(
        pred["baseline"], np.broadcast_to(d["y"][:10].reshape(-1, 2).mean(0), d["y"].shape)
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
            "configuration_id": np.repeat(ids, 512),
            "coords_m": np.concatenate([query[i][0] for i in ids]),
            "node_index": np.concatenate([query[i][1] for i in ids]),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(x),
            "description": "Original disjoint civil low-load static coupon geometry configurations",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_elastic_plate_research",
            "seed": 21517,
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    for k in (
        "dataset.npz",
        "report.json",
        "predictions.npz",
        "plan.json",
        "study.json",
        "plate.png",
    ):
        evidence[k] = src[k]
    evidence["native_derivative_manifest.json"] = (
        json.dumps(
            {
                "source_archives_sha256": [sha(p.read_bytes()) for p in (raw_a, raw_b, mesh)],
                "original_member_hashes": original,
                "modified_members": redacted,
                "derived_members": derivatives,
                "omissions": "Full raw FRD and INP decks from all cases and full original fields except case_13 and mesh_2 retained in private original archives; public exact .geo and every actual geometry, connectivity and original 512 query fields are preserved. Empty native files and redundant source script not repeated. No binary or fake CAD.",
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
            "schema": "pinneapple.civil_3d_plate/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "members": members,
            "geometry": "All 19 original 3D Gmsh geometry sources and exact C3D10 mesh nodes/connectivity, all 512 native per-case query fields; full original native field arrays publicly retained only for case_13 and mesh_2; all originals retained privately.",
            "publication_blockers": [],
            "redaction": "Private execution paths only in original logs; original/distributed/derived hashes separate",
        },
    )
    metrics = {
        f"{role}/{k}_{j}": v
        for role, u in r["metrics"].items()
        for k, m in u.items()
        for j, v in m.items()
    }
    metrics["locked/predicted_left_axial_bc"] = next(
        g["value"] for g in r["gates"] if g["check_id"] == "predicted_left_axial_bc"
    )
    title = "Original low-load civil 3D elastic perforated plate pointwise axial model"
    tr = TrustReport(
        [
            checagem_booleana(
                "original locked axial stress and validation gates", False, critica=True
            ),
            checagem_booleana("physical qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original numerical research model, no refitting.",
        "inputs": [{"name": k, "unit": u} for k, u in zip(INPUTS, UNITS, strict=True)],
        "outputs": [{"name": k, "unit": "1"} for k in OUTPUTS],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: stress relative L2 worse than training-only pooled mean baseline, original failed gates retained.",
            "Axial-only response, lower static civilian coupon, not full stress/force equilibrium or physical test qualification. Original 3D solver numerical study distinct from 2D reference. No STEP.",
        ],
        "architecture": "8–64–64–2 GELU MLP with train-only scaling",
        "architecture_config": {"layers": [8, 64, 64, 2]},
        "training_config": {"epochs": 80, "seed": 21517},
        "cost": {"trainable_parameters": 4866},
        "validation_metrics": metrics,
        "reference_source": "Original Gmsh 4.13.1 and CalculiX 2.20 native C3D10 low-load civilian plate coupon 16 design groups plus mesh levels",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "CalculiX 2.20/Gmsh 4.13.1",
            "seed": 21517,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "civil-elastic"],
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
        "adapter": "external_civil_elastic_plate_research",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "civil-elastic"],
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
        "description": "8192 actual native sample rows, 16 design and 3 refinement geometry sources and actual complete mesh coordinates/connectivity, all original 512 query stress/displacement/strain/reaction arrays, exact representative full field files; omitted bulk originals remain private and explicitly manifested.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-elastic"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint groups 10/3/3",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original native query input, output or index/coordinates",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, len(original), len(redacted), len(derivatives))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw_a", "raw_b", "mesh", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw_a, a.raw_b, a.mesh, a.out)
