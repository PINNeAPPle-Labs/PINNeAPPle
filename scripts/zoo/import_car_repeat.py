"""Register a repeat checkpoint against its already-registered exact old dataset, and separate native sensitivity evidence."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from prepare_github_artifact_stage import SENSITIVE

from pinneapple_analysis.trust.trust_report import TrustReport, checagem_booleana

PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3934"
SOURCE = "b48bc0693a8a67154c3f831965a928c7d941a53b"
OLD = "campaign_automotive_full_car_impact"
NEW = OLD + "_repeat80"
DATA = "campaign_native_car_mesh_time_sensitivity_data"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def spec(p):
    return {
        "size": p.stat().st_size,
        "sha256": hashlib.file_digest(p.open("rb"), "sha256").hexdigest(),
    }


def stage(inputs, source_stage, catalogue, out):
    actual = json.loads((catalogue / "manifest.json").read_text())
    old = actual["models"][OLD]
    ds = old["dataset"]
    previous = json.loads((catalogue / "assets/models" / OLD / "model_card.json").read_text())
    known = json.loads((source_stage / "assets/datasets" / ds / "evidence.json").read_text())
    known_hash = {x["name"]: x["sha256"] for x in known["members"]}
    mdir = out / "assets/models" / NEW
    mdir.mkdir(parents=True)
    ddir = out / "assets/datasets" / DATA
    ddir.mkdir(parents=True)
    members, omitted, blockers, sources, arrays, splits = [], [], [], [], {}, {}
    with zipfile.ZipFile(inputs / "repeat090.zip") as z:

        def read(n):
            return z.read("repeat/" + n)

        original_card = json.loads(read("model/card.json"))
        summary = json.loads(read("industrial_summary.json"))
        report = json.loads(read("locked_veriphysics.json"))
        link = json.loads(read("model/industrial_veriphysics.json"))
        scope = json.loads(read("repeat_scope.json"))
        archive_reuse = json.loads(read("archive_reuse.json"))
        checkpoint = read("model/model.pt")
        ck = sha(checkpoint)
        payload = torch.load(io.BytesIO(checkpoint), weights_only=True, map_location="cpu")
        if ck == previous["data_lineage"]["checkpoint_sha256"] or ck != sha(
            next(inputs.glob("model*.pt")).read_bytes()
        ):
            raise ValueError("repeat checkpoint identity not distinct/matched")
        if (
            archive_reuse["prior"]["model_sha256"] != previous["data_lineage"]["checkpoint_sha256"]
            or scope["new_cases"] != 0
            or scope["fresh_validation"]
            or not scope["previously_exposed_locked"]
            or not scope["prior_split_exact"]
        ):
            raise ValueError("repeat scope mismatch")
        if (
            summary["split"] != previous["data_lineage"]["split"]
            or sha(read("dataset/manifest.json"))
            != previous["data_lineage"]["dataset_manifest_sha256"]
        ):
            raise ValueError("same dataset/split not exact")
        dm = json.loads(read("dataset/manifest.json"))
        for row in dm["designs"]:
            n = "dataset/" + row["file"]
            if sha(read(n)) != row["sha256"] or known_hash[n] != row["sha256"]:
                raise ValueError("repeat source design differs")
        if (
            payload["config"] != original_card["model"]["config"]
            or original_card["training"]["epochs"] != 80
            or report["verdict"] != "REJECT"
            or link["sha256"] != sha(read("locked_veriphysics.json"))
            or summary["production_approved"]
        ):
            raise ValueError("repeat training/report mismatch")
        (mdir / "weights.pt").write_bytes(checkpoint)
        dump(
            mdir / "config.json",
            {
                "adapter": "lpm_campaign",
                "model": payload["config"],
                "field_scales": original_card["family"]["field_scale"],
                "campaign_verdict": "REJECT",
            },
        )
        tr = TrustReport(
            [
                checagem_booleana(
                    "original repeat VeriPhysics verdict REJECT", False, critica=True
                ),
                checagem_booleana("independent fresh physical qualification", None),
            ],
            model=NEW,
        )
        new = {
            **previous,
            "name": NEW,
            "task": original_card["family"]["title"]
            + " — 80-epoch repeat on previously exposed split",
            "description": "Original distinct repeat checkpoint; reuses exact already registered six-case native dataset with original 3/1/2 group split. No new training cases or fresh independent validation.",
            "architecture": original_card["model"]["class"],
            "architecture_config": payload["config"],
            "training_config": original_card["training"],
            "cost": {
                "trainable_parameters": original_card["model"]["parameters"],
                "wall_time_s": original_card["training"]["seconds"],
            },
            "validation_metrics": {
                "validation/relative_l2": original_card["held_out"]["relative_l2"],
                "locked/relative_l2": original_card["locked_test"]["relative_l2"],
            },
            "known_limitations": [
                summary["limits"],
                summary["uq_note"],
                "Previously exposed locked split, no fresh qualification. Both locked designs OOD. Original REJECT, no deployment approval.",
            ],
            "reference_source": "Same original numerical labels on previously exposed locked split; repeat, not fresh independent validation",
            "citation": PR,
            "trust_report": tr.to_dict(),
            "trust_override": {
                "reason": "Original repeat REJECT, previously exposed split, no deployment approval",
                "by": "scripts/zoo/import_car_repeat.py",
                "decision": "REJECT",
                "at": original_card["created_at"],
            },
            "provenance": {
                "solver": "LargePhysicsModel",
                "library_version": "1.2.0",
                "seed": original_card["training"]["seed"],
                "data_hash": "sha256:" + summary["dataset"]["dataset_manifest_sha256"],
                "commit": SOURCE,
                "runtime_commit": original_card["commit"],
            },
            "data_lineage": {
                "dataset": ds,
                "source_commit": SOURCE,
                "source_pr": PR,
                "runtime_commit": original_card["commit"],
                "checkpoint_sha256": ck,
                "dataset_manifest_sha256": summary["dataset"]["dataset_manifest_sha256"],
                "split": summary["split"],
                "original_model": OLD,
                "previously_exposed_locked": True,
                "fresh_validation": False,
                "new_training_cases": 0,
                "repeat_evidence_dataset": DATA,
                "environment": original_card["environment"],
                "original_veriphysics_report_sha256": sha(read("locked_veriphysics.json")),
            },
        }
        dump(mdir / "model_card.json", new)
    with zipfile.ZipFile(ddir / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as zz:

        def add(n, raw, archive_sha, source_member, selected):
            p = Path(n)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe artifact path")
            ss = {
                "name": n,
                "sha256": sha(raw),
                "size": len(raw),
                "original_archive_sha256": archive_sha,
                "original_archive_member": source_member,
            }
            if selected and any(x in raw for x in SENSITIVE):
                if p.suffix in (".json", ".log") and not any(x in raw for x in SENSITIVE[3:]):
                    blockers.append({"name": n, "sha256": ss["sha256"]})
                else:
                    selected = False
            if selected:
                zz.writestr(n, raw)
                members.append(ss)
            else:
                omitted.append(
                    {
                        **ss,
                        "reason": "Full original retained privately; original training data already registered or raw sensitivity history compacted.",
                    }
                )

        r = inputs / "repeat090.zip"
        rz = spec(r)["sha256"]
        sources.append(rz)
        with zipfile.ZipFile(r) as z:
            for i in z.infolist():
                if i.is_dir():
                    continue
                n = i.filename
                add(
                    n,
                    z.read(i),
                    rz,
                    n,
                    not (
                        n.startswith("repeat/dataset/")
                        or n.endswith("model.pt")
                        or n.endswith(".html")
                        or n.endswith(".png")
                    ),
                )
        raw = (inputs / "sensitivity090.json").read_bytes()
        add("sensitivity090.json", raw, sha(raw), "sensitivity090.json", True)
        for source in sorted(inputs.glob("*_090.zip")):
            label = source.name.split("_")[0]
            zsha = spec(source)["sha256"]
            sources.append(zsha)
            with zipfile.ZipFile(source) as z:
                prov = json.loads(z.read(f"{label}/provenance.json"))
                native = prov["native_manifest"]
                study = json.loads(z.read(f"{label}/study.json"))
                if (
                    prov["production_approved"]
                    or study["production_approved"]
                    or native["status"] != "completed"
                ):
                    raise ValueError("native sensitivity scope/status mismatch")
                for f, digest in native["artifact_sha256"].items():
                    if sha(z.read(f"{label}/ccx/{f}")) != digest:
                        raise ValueError("native sensitivity original CCX file digest mismatch")
                with np.load(
                    io.BytesIO(z.read(f"{label}/native_fields.npz")), allow_pickle=False
                ) as a:
                    for k in ("query_m", "target", "time_s", "total_energy_j", "work_j"):
                        if not np.isfinite(a[k]).all():
                            raise ValueError("nonfinite source")
                    if len(a["time_s"]) != study["time_samples"]:
                        raise ValueError("native sample count mismatch")
                    arrays.update(
                        {
                            f"{label}__query_m": a["query_m"],
                            f"{label}__target": a["target"],
                            f"{label}_history__time_s": a["time_s"],
                            f"{label}_history__total_energy_j": a["total_energy_j"],
                            f"{label}_history__work_j": a["work_j"],
                        }
                    )
                    splits[label] = {
                        "n": len(a["query_m"]),
                        "description": "Exact original native final field sample; sensitivity only, not training data.",
                    }
                    splits[label + "_history"] = {
                        "n": len(a["time_s"]),
                        "description": "Original native global time/energy/work histories; full nodal fields retained privately.",
                    }
                for i in z.infolist():
                    if i.is_dir():
                        continue
                    n = i.filename
                    selected = not n.endswith("native_fields.npz") and (
                        Path(n).suffix in (".npz", ".obj", ".inp", ".json", ".sta")
                    )
                    add("native/" + n, z.read(i), zsha, n, selected)
    if len(splits) != 8:
        raise ValueError("expected four distinct sensitivity cases")
    np.savez_compressed(ddir / "data.npz", **arrays)
    scope = {
        "kind": "compact_original_native_sensitivity",
        "original_member_count": len(members) + len(omitted),
        "distributed_member_count": len(members),
        "private_staged_member_count": len(omitted),
        "private_staged_member_bytes": sum(x["size"] for x in omitted),
        "full_original_evidence_available": False,
        "raw_originals_retained_privately": True,
    }
    dump(
        ddir / "evidence.json",
        {
            "schema": "pinneapple.repeated_checkpoint_native_sensitivity/1",
            "members": members,
            "compact_omitted_members": omitted,
            "compact_distribution": scope,
            "publication_blockers": blockers,
            "source_archive_sha256": sources,
            "source_pr": PR,
            "source_commit": SOURCE,
            "repeat_checkpoint": NEW,
            "original_training_dataset": ds,
            "previously_exposed_locked": True,
            "new_training_cases": 0,
            "new_sensitivity_cases": 4,
            "model_generated": False,
        },
    )
    meta = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_commit": SOURCE,
        "source_pr": PR,
    }
    model = {
        **meta,
        "adapter": "lpm_campaign",
        "tier": "experimental",
        "group": "native research campaigns",
        "dataset": ds,
        "task": new["task"],
        "tags": ["native campaign", "experimental", "LPM", "repeat"],
        "guard_metrics": ["locked/relative_l2"],
        "card_tolerance": 0.001,
        "trust_decision": "REJECT",
        "production_approved": False,
        "hf_repo": "PINNeAPPle-Labs/" + NEW.replace("_", "-"),
        "repo_type": "model",
        "files": {p.name: spec(p) for p in mdir.iterdir()},
    }
    data = {
        **meta,
        "title": "Four native civil car early-contact mesh/time sensitivity cases and repeat evidence",
        "description": "Actual distinct axial or time sensitivity studies, final native query fields and global time/energy/work histories, geometry and native solver inputs. Full nodal histories remain private; original repeat reports identify previous six-case training dataset, not new training or locked samples.",
        "source": PR,
        "citation": PR,
        "verification": "Four numerical sensitivity examples; no production/crashworthiness qualification. Original distinct model repeat REJECT on previously exposed split.",
        "license": "apache-2.0",
        "experimental": True,
        "tabular": False,
        "model_generated": False,
        "publication_blockers": blockers,
        "tags": ["experimental", "native sensitivity", "no new training cases"],
        "hf_repo": "PINNeAPPle-Labs/" + DATA.replace("_", "-"),
        "repo_type": "dataset",
        "files": {p.name: spec(p) for p in ddir.iterdir()},
        "splits": splits,
        "split_rule": "Four native sensitivity cases and their global time histories; no new train/validation/locked designation.",
        "columns": {
            k: {
                "unit": u,
                "dtype": "float64",
                "description": "Exact array extracted from original native sensitivity fields",
            }
            for k, u in [
                ("query_m", "m"),
                ("target", "original field units"),
                ("time_s", "s"),
                ("total_energy_j", "J"),
                ("work_j", "J"),
            ]
        },
        "native_evidence_scope": scope,
        "source_archive_sha256": sources,
    }
    dump(out / "manifest.fragment.json", {"models": {NEW: model}, "datasets": {DATA: data}})
    print(NEW, ck, ds, "four sensitivity cases", len(members), len(omitted), "members")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("source_stage", type=Path)
    p.add_argument("catalogue", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.inputs, a.source_stage, a.catalogue, a.out)
