"""Stage the four admitted civil profiled coupon cases, explicitly not a trained campaign."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from prepare_github_artifact_stage import SENSITIVE

PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3794"
SOURCE = "6d284703940e5a136af1f6e606512293ec71bdd1"
NAME = "campaign_native_profiled_coupon_partial_data"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def stage(source, out):
    target = out / "assets" / "datasets" / NAME
    target.mkdir(parents=True)
    arrays, splits, members, omitted, blockers = {}, {}, [], [], []
    archive_sha = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
    with (
        zipfile.ZipFile(source) as z,
        zipfile.ZipFile(target / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as zz,
    ):
        manifest = json.loads(z.read("coupon_gp/native_manifest.json"))
        if len(manifest["cases"]) != 4:
            raise ValueError("expected four admitted original cases")
        for label, design in manifest["cases"].items():
            if label != design["label"]:
                raise ValueError("manifest label mismatch")
            for name, spec in design["files"].items():
                raw = z.read(f"coupon_gp/native/{label}/{name}")
                if sha(raw) != spec["sha256"] or len(raw) != spec["bytes"]:
                    raise ValueError("source original native artifact digest mismatch")
            name = "coupon_gp/dataset/designs/" + label + ".npz"
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as d:
                if not all(np.isfinite(d[k]).all() for k in d.files):
                    raise ValueError("nonfinite original data")
                split = label.replace("-", "_")
                arrays[f"{split}__query"] = d["query"]
                arrays[f"{split}__target"] = d["target"]
                splits[split] = {
                    "n": len(d["query"]),
                    "description": "Original admitted numerical field, no training or locked split.",
                }
        for i in z.infolist():
            if i.is_dir():
                continue
            p = Path(i.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe source archive path")
            raw = z.read(i)
            chosen = i.filename.endswith(
                ("configuration.json", "pipeline_status.json", "native_manifest.json")
            ) or (
                i.filename.startswith("coupon_gp/")
                and (p.suffix in (".npz", ".obj", ".inp") or p.name == "provenance.json")
            )
            n = (
                i.filename.removeprefix("coupon_gp/")
                if i.filename.startswith("coupon_gp/native/")
                else i.filename
            )
            spec = {
                "name": n,
                "sha256": sha(raw),
                "size": len(raw),
                "original_archive_member": i.filename,
            }
            if chosen and any(marker in raw for marker in SENSITIVE):
                if p.suffix == ".json" and not any(marker in raw for marker in SENSITIVE[3:]):
                    blockers.append({"name": n, "sha256": spec["sha256"]})
                else:
                    chosen = False
            if not chosen:
                omitted.append(
                    {
                        **spec,
                        "reason": "Original retained privately; compact partial evidence distribution.",
                    }
                )
                continue
            zz.writestr(n, raw)
            members.append(spec)
        for n in [
            "elastoplastic_profiled_coupon/pipeline_status.json",
            "coupon_fixed/pipeline_status.json",
            "coupon_gp/pipeline_status.json",
        ]:
            status = json.loads(z.read(n))
            if status["state"] != "failed" or status["production_approved"]:
                raise ValueError("source recorded failure status changed")
    np.savez_compressed(target / "data.npz", **arrays)
    scope = {
        "kind": "compact_partial_original_evidence",
        "original_member_count": len(members) + len(omitted),
        "distributed_member_count": len(members),
        "private_staged_member_count": len(omitted),
        "private_staged_member_bytes": sum(x["size"] for x in omitted),
        "full_original_evidence_available": False,
        "raw_originals_retained_privately": True,
    }
    dump(
        target / "evidence.json",
        {
            "schema": "pinneapple.native_partial_evidence/1",
            "members": members,
            "compact_omitted_members": omitted,
            "compact_distribution": scope,
            "source_archive_sha256": archive_sha,
            "source_pr": PR,
            "source_commit": SOURCE,
            "publication_blockers": blockers,
            "model_generated": False,
            "planned_cases": 12,
            "admitted_cases": 4,
            "campaign_status": "failed at fifth native case; no model fitted",
        },
    )
    files = {
        p.name: {"size": p.stat().st_size, "sha256": sha(p.read_bytes())} for p in target.iterdir()
    }
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "model_generated": False,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Partial civil profiled elastoplastic coupon native data",
        "description": "Four originally admitted civil coupon solutions, with original mesh, native fields, solver input, normalized data and failed campaign status. Fifth case failed; no checkpoint fitted. Not a complete campaign or a training/validation split.",
        "source": PR,
        "citation": PR,
        "license": "apache-2.0",
        "verification": "Original partial native numerical evidence; not independent physical qualification. Campaign failed before training.",
        "experimental": True,
        "tabular": False,
        "tags": ["experimental", "native data", "partial campaign", "no trained model"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "files": files,
        "splits": splits,
        "split_rule": "Four independent original admitted native cases, no train/validation/locked split.",
        "columns": {
            "query": {
                "unit": "normalized",
                "dtype": "float32",
                "description": "Original numerical query coordinates",
            },
            "target": {
                "unit": "normalized",
                "dtype": "float32",
                "description": "Original numerical field target",
            },
        },
        "native_evidence_scope": scope,
        "publication_blockers": blockers,
        "source_archive_sha256": archive_sha,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: entry}})
    print(NAME, len(members), len(omitted), len(blockers), "original members; no model")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.source, a.out)
