"""Stage exact original laminar civil elbow native CFD and section model."""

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

NAME = "campaign_civil_laminar_elbow"
DATASET = NAME + "_data"
SOURCE = "6b48bb5b22f7a387102fb60d292d99e6d1bf9114"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3978"
CP = "1f2457da3a2105d086f8ad729a196e8cfe4ce572845eac1292a1ab5afadce329"
DATA = "1dc64b446720f0c0e5dac6224f96b6e462c39bc719b1eeb566d2832cf61fa339"
INPUTS = ["diameter_m", "Re", "radius_over_D", "arc_fraction"]
OUTPUTS = ["kinematic_pressure_over_straight_drop", "section_mean_axial_speed_over_U"]


def stage(compact, native, out):
    import torch

    src = read_zip(compact)
    cp = src["model.pt"]
    data = src["dataset.npz"]
    d = arrays(data)
    r = json.loads(src["report.json"])
    assert sha(cp) == CP == r["model_sha256"] and sha(data) == DATA == r["dataset_sha256"]
    assert r["status"] == "REJECT" and d["x"].shape == (20, 48, 4) and d["y"].shape == (20, 48, 2)
    assert r["split"] == {
        "train": list(range(12)),
        "dev": list(range(12, 16)),
        "locked": list(range(16, 20)),
    }
    evidence = {}
    original = {}
    redacted = {}
    with zipfile.ZipFile(native) as z:
        assert z.read("campaign/dataset.npz") == data
        for i in range(20):
            base = f"campaign/case_{i:02}/"
            v = arrays(z.read(base + "fields.npz"))
            m = json.loads(z.read(base + "metrics.json"))
            np.testing.assert_array_equal(v["x"], d["x"][i])
            np.testing.assert_array_equal(v["y"], d["y"][i])
            assert (
                v["centers_m"].shape == (3072, 3)
                and v["U_m_s"].shape == (3072, 3)
                and v["p_kinematic"].shape == (3072,)
                and len(v["phi_m3_s"]) > 3072
            )
            assert m["solver_converged"] and m["mesh_ok"]
        for n in z.namelist():
            p = PurePosixPath(n)
            if n.endswith("/") or not (
                p.parts[0] == "campaign"
                and len(p.parts) > 2
                or p.parts[0] == "pilot"
                and len(p.parts) > 1
            ):
                continue
            if ".." in p.parts or p.is_absolute():
                raise ValueError("unsafe original native path")
            b = z.read(n)
            if len(b) == 0:
                continue
            if b.startswith(b"\x7fELF") or b.startswith(b"MZ"):
                raise ValueError("unexpected executable in source archive")
            original[n] = sha(b)
            if b"/workspace/" in b:
                assert p.name.startswith("log.")
                b = re.sub(
                    rb"/workspace/[^\s\"]+",
                    lambda m: b"<redacted-path>/" + m.group(0).rsplit(b"/", 1)[-1],
                    b,
                )
                redacted[n] = {
                    "original_sha256": original[n],
                    "distributed_sha256": sha(b),
                    "transformation": "private execution directory path only, basename preserved; all numerical content untouched",
                }
            assert not any(t in b for t in BAD)
            evidence[n] = b
    state = torch.load(io.BytesIO(cp), weights_only=True, map_location="cpu")
    x = d["x"][:12].reshape(-1, 4)
    np.testing.assert_array_equal(state["mean"], x.mean(0))
    np.testing.assert_array_equal(state["scale"], x.std(0).clip(1e-9))
    p = arrays(src["predictions.npz"])
    np.testing.assert_array_equal(p["baseline"], np.broadcast_to(d["y"][:12].mean(0), d["y"].shape))
    mdir = out / "assets/models" / NAME
    ddir = out / "assets/datasets" / DATASET
    mdir.mkdir(parents=True)
    ddir.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["split"].items():
        x = d["x"][ids].reshape(-1, 4)
        y = d["y"][ids].reshape(-1, 2)
        cols = {
            **{k: x[:, j] for j, k in enumerate(INPUTS)},
            **{k: y[:, j] for j, k in enumerate(OUTPUTS)},
            "configuration_id": np.repeat(ids, 48),
            "section_index": np.tile(np.arange(48), len(ids)),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(x),
            "description": "Original geometry groups and 48 actual section rows/config",
        }
    np.savez_compressed(ddir / "data.npz", **normal)
    (mdir / "weights.pt").write_bytes(cp)
    dump(
        mdir / "config.json",
        {
            "adapter": "external_civil_elbow_section_research",
            "original_verification": {"research_verdict": "REJECT"},
        },
    )
    for k in (
        "dataset.npz",
        "report.json",
        "predictions.npz",
        "plan.json",
        "study.json",
        "elbow.png",
    ):
        evidence[k] = src[k]
    evidence["native_redaction_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": original,
                "modified_members": redacted,
                "omissions": "empty native files and redundant source script already pinned; no solver binary",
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
            "schema": "pinneapple.civil_laminar_elbow/1",
            **lineage,
            "source_pr": PR,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "All 20 original curved O-grid OpenFOAM meshes, field snapshots and section samples, three mesh tiers plus straight comparator; no CAD or joined solid",
            "publication_blockers": [],
            "redaction": "Private execution paths only in original raw logs; original/distributed hashes separate",
        },
    )
    metrics = {
        f"{role}/{k}_{j}": v
        for role, u in r["metrics"].items()
        for k, m in u.items()
        for j, v in m.items()
    }
    for k in ("predicted_section_mean_error", "predicted_positive_drop"):
        metrics[f"locked/{k}"] = next(g["value"] for g in r["gates"] if g["check_id"] == k)
    title = "Original civil laminar-water elbow numerical section-average surrogate"
    tr = TrustReport(
        [
            checagem_booleana(
                "original locked mean field comparator and accuracy", False, critica=True
            ),
            checagem_booleana("experimental qualification", None),
        ],
        model=NAME,
    )
    card = {
        "name": NAME,
        "version": "0.1.0",
        "task": title,
        "description": "Exact original numerical research checkpoint; no refitting.",
        "inputs": [{"name": k, "unit": "m" if k == "diameter_m" else "1"} for k in INPUTS],
        "outputs": [{"name": k, "unit": "1"} for k in OUTPUTS],
        "validity_range": {
            k: [float(normal["train__" + k].min()), float(normal["train__" + k].max())]
            for k in INPUTS
        },
        "known_limitations": [
            "Original REJECT: pressure and velocity locked errors worse than original training-only mean section profile.",
            "Surrogate predicts only section-average normalized quantities, not full 3D conservation, turbulence, wall flux, original turbulent preset or experimental validation.",
        ],
        "architecture": "4–64–64–2 GELU MLP, train-only input scaling",
        "architecture_config": {"layers": [4, 64, 64, 2]},
        "training_config": {"epochs": 80, "seed": 22017},
        "cost": {"trainable_parameters": 4610},
        "validation_metrics": metrics,
        "reference_source": "Original OpenFOAM v1912 laminar-water curved O-grid native data, 20 independent geometry groups, straight reference and mesh sensitivity",
        "data_lineage": {"dataset": DATASET, **lineage, "original_report": r},
        "provenance": {
            "solver": "OpenFOAM v1912",
            "seed": 22017,
            "library_version": "1.2.0",
            "commit": SOURCE,
            "data_hash": "sha256:" + DATA,
        },
        "license": "apache-2.0",
        "citation": PR,
        "tags": ["experimental", "civil-fluid"],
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
        "adapter": "external_civil_elbow_section_research",
        "dataset": DATASET,
        "task": title,
        "tier": "experimental",
        "group": "native research campaigns",
        "tags": ["experimental", "civil-fluid"],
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
        "description": "960 original section-average samples, full native 20 curved O-grid meshes and fields U, p, phi, plus three mesh levels, straight verification and pilot. Private execution paths in logs redacted only with separate hashes. No solver binary.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT; no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-fluid"],
        "hf_repo": "PINNeAPPle-Labs/" + DATASET.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original disjoint 12/4/4 geometry configurations",
        "columns": {
            k: {
                "unit": "m" if k == "diameter_m" else "1",
                "dtype": str(v.dtype),
                "description": "Original section reference or group",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs(ddir),
    }
    dump(out / "manifest.fragment.json", {"models": {NAME: m}, "datasets": {DATASET: data}})
    print(NAME, CP, DATA, len(redacted), len(original))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
