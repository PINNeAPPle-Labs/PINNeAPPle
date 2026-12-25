"""Archive original visual/numerical derivatives, not new simulations or trained models."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import zstandard
from PIL import Image
from prepare_github_artifact_stage import SENSITIVE

PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3792"
SOURCE = "3bea6756a5469fad286f11a2f089a2392710f393"
NAME = "campaign_native_industrial_visual_derivatives_data"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def stage(inputs, original_data, out):
    target = out / "assets" / "datasets" / NAME
    target.mkdir(parents=True)
    members, omitted, sources, arrays, splits, case_index = [], [], [], {}, {}, {}
    prior = defaultdict(list)
    for p in (original_data / "assets" / "datasets").glob("*/evidence.json"):
        for x in json.loads(p.read_text())["members"]:
            prior[x["sha256"]].append({"dataset": p.parent.name, "member": x["name"]})
    with zipfile.ZipFile(target / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as zz:
        for source in inputs:
            with zipfile.ZipFile(source) as z:
                archive_sha = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
                sources.append(archive_sha)
                index = {
                    name: checksum
                    for checksum, name in (
                        ln.split(maxsplit=1)
                        for ln in z.read("SHA256SUMS.txt").decode().splitlines()
                    )
                }
                for n, digest in index.items():
                    if sha(z.read(n)) != digest:
                        raise ValueError("original archive checksum mismatch")
                prefix = source.stem.removeprefix("PINNeAPPle_")
                for i in z.infolist():
                    if i.is_dir():
                        continue
                    p = Path(i.filename)
                    if p.is_absolute() or ".." in p.parts:
                        raise ValueError("unsafe archive path")
                    r = z.read(i)
                    n = f"{prefix}/{i.filename}"
                    spec = {
                        "name": n,
                        "sha256": sha(r),
                        "size": len(r),
                        "original_archive_sha256": archive_sha,
                        "original_archive_member": i.filename,
                    }
                    if p.suffix == ".blend":
                        with zstandard.ZstdDecompressor().stream_reader(
                            io.BytesIO(r), read_across_frames=True
                        ) as reader:
                            unpacked = reader.read(60_000_001)
                        if len(unpacked) > 60_000_000 or not unpacked.startswith(b"BLENDER"):
                            raise ValueError("unverified Blender original")
                        # All original compressed scene files have embedded runtime-local paths.
                        if any(x in unpacked for x in SENSITIVE):
                            omitted.append(
                                {
                                    **spec,
                                    "reason": "Embedded runtime-local path in original compressed Blender binary; original retained privately. Scene JSON available.",
                                }
                            )
                            continue
                    if any(marker in r for marker in SENSITIVE):
                        if p.suffix == ".png" and not any(marker in r for marker in SENSITIVE[3:]):
                            with Image.open(io.BytesIO(r)) as im:
                                clean = Image.fromarray(np.asarray(im))
                                buf = io.BytesIO()
                                clean.save(buf, format="PNG")
                                sanitized = buf.getvalue()
                                with Image.open(io.BytesIO(sanitized)) as check:
                                    if not np.array_equal(np.asarray(im), np.asarray(check)):
                                        raise ValueError("visual pixel content changed")
                            if any(marker in sanitized for marker in SENSITIVE):
                                raise ValueError("private metadata remains")
                            omitted.append(
                                {
                                    **spec,
                                    "reason": "Runtime-local image metadata; exact source retained privately.",
                                }
                            )
                            spec = {
                                **spec,
                                "name": n + ".public.png",
                                "sha256": sha(sanitized),
                                "size": len(sanitized),
                                "original_name": n,
                                "original_sha256": sha(r),
                                "transform": "metadata removed, original pixel array unchanged",
                            }
                            n = spec["name"]
                            r = sanitized
                        else:
                            raise ValueError("non-public visual derivative")
                    if p.suffix == ".html" and any(
                        marker in r
                        for marker in (
                            b"https://",
                            b"http://",
                            b"fetch(",
                            b"XMLHttpRequest",
                            b"<script src",
                        )
                    ):
                        raise ValueError("interactive viewer not self-contained")
                    if p.name == "scene.json":
                        d = json.loads(r)
                        split = p.parent.name
                        if d["verdict"] != "REJECT" or d["production_approved"]:
                            raise ValueError("source verdict changed")
                        matches = {k: prior[v] for k, v in d["source_sha256"].items()}
                        if not all(matches.values()):
                            raise ValueError(
                                "original source dataset/prediction/report not matched"
                            )
                        query = np.asarray(d["query"], dtype=np.float64)
                        native = np.column_stack([f["native"] for f in d["fields"]])
                        pred = np.column_stack([f["prediction"] for f in d["fields"]])
                        error = np.column_stack([f["error"] for f in d["fields"]])
                        if not all(
                            np.isfinite(x).all() for x in (query, native, pred, error)
                        ) or not np.allclose(pred - native, error, rtol=1e-10, atol=1e-10):
                            raise ValueError("invalid original displayed values")
                        arrays.update(
                            {
                                f"{split}__query_m": query,
                                f"{split}__native": native,
                                f"{split}__prediction": pred,
                                f"{split}__error": error,
                            }
                        )
                        splits[split] = {
                            "n": len(query),
                            "description": "Original displayed locked sample; visualization derivative, not new train/test data.",
                        }
                        case_index[split] = {
                            "label": d["label"],
                            "source_sha256": d["source_sha256"],
                            "matched_original_sources": matches,
                            "fields": [{"name": f["name"], "unit": f["unit"]} for f in d["fields"]],
                            "geometry_context": d["mesh_context"],
                            "verdict": d["verdict"],
                        }
                    zz.writestr(n, r)
                    members.append(spec)
    if len(splits) != 7:
        raise ValueError("expected seven original visual cases")
    np.savez_compressed(target / "data.npz", **arrays)
    scope = {
        "kind": "visualization_derivative_original_archive",
        "original_member_count": sum("transform" not in m for m in members) + len(omitted),
        "distributed_member_count": len(members),
        "distributed_original_member_count": sum("transform" not in m for m in members),
        "distributed_derivative_member_count": sum("transform" in m for m in members),
        "private_staged_member_count": len(omitted),
        "private_staged_member_bytes": sum(x["size"] for x in omitted),
        "full_original_evidence_available": not omitted,
        "raw_originals_retained_privately": True,
    }
    dump(
        target / "evidence.json",
        {
            "schema": "pinneapple.native_visualization_evidence/1",
            "members": members,
            "compact_omitted_members": omitted,
            "compact_distribution": scope,
            "source_archive_sha256": sources,
            "source_pr": PR,
            "source_commit": SOURCE,
            "cases": case_index,
            "model_generated": False,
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
        "title": "Original industrial LPM visual comparison derivatives (seven cases)",
        "description": "Exact original scene JSON, signed numerical comparison arrays, PNGs, offline HTML and point-cloud PLY, all derived from already registered expanded research models. No new native labels, simulated geometry or trained checkpoint. Original compressed scene binaries with runtime-local paths remain private.",
        "source": PR,
        "citation": PR,
        "license": "apache-2.0",
        "verification": "All seven original model source reports REJECT; visualization only, not independent validation.",
        "experimental": True,
        "tabular": False,
        "tags": ["experimental", "visualization derivative", "no trained model"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "files": files,
        "splits": splits,
        "split_rule": "Seven already archived locked comparison examples; not new training/evaluation groups.",
        "columns": {
            k: {
                "unit": "m" if k == "query_m" else "Original field units (see scene JSON)",
                "dtype": "float64",
                "description": "Exact original displayed array",
            }
            for k in ("query_m", "native", "prediction", "error")
        },
        "native_evidence_scope": scope,
        "source_archive_sha256": sources,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: entry}})
    print(
        NAME,
        len(members),
        len(omitted),
        "source-matched cases",
        len(splits),
        "bytes",
        sum(x["size"] for x in files.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("original_data", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    stage(a.inputs, a.original_data, a.out)
