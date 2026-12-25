"""Stage original authorized generic CAD research geometries without inventing learned models.

Only exact recorded formats are exposed. Private source documents, unsupported source
inputs, binary build logs and large raw results remain private with separate digest metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

FORMATS = {
    ".step": "step",
    ".stp": "step",
    ".stl": "stl",
    ".scad": "scad",
    ".msh": "msh",
    ".fcstd": "fcstd",
    ".glb": "glb",
}
BAD = (b"/workspace/", b"/home/agent/", b"libfile_", b"HF_TOKEN", b"Authorization:", b"ghp_")
REPO = "https://github.com/PINNeAPPle-Labs/PINNeAPPle"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def checked_geometry(fmt, raw):
    if fmt == "step" and not raw.lstrip().startswith(b"ISO-10303-21;"):
        raise ValueError("original STEP signature mismatch")
    if fmt == "msh" and not raw.startswith(b"$MeshFormat"):
        raise ValueError("original Gmsh signature mismatch")
    if fmt == "glb" and raw[:4] != b"glTF":
        raise ValueError("original GLB signature mismatch")
    if fmt == "fcstd" and raw[:2] != b"PK":
        raise ValueError("original FreeCAD container signature mismatch")
    if fmt == "stl" and not (
        raw.lstrip().startswith(b"solid")
        or len(raw) >= 84
        and 84 + 50 * int.from_bytes(raw[80:84], "little") == len(raw)
    ):
        raise ValueError("original STL signature mismatch")


def stage(source, out, name, pr, commit, budget):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("exact source revision required")
    d = out / "assets" / "datasets" / name
    d.mkdir(parents=True)
    manifest_path = out / "manifest.fragment.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"models": {}, "datasets": {}}
    )
    gp = out / "geometry.fragment.json"
    archive = json.loads(gp.read_text()) if gp.exists() else {}
    source_digest = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
    groups = defaultdict(list)
    omitted = []
    members = []
    aliases = {}
    selected = []
    with zipfile.ZipFile(source) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            p = Path(i.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe source archive member")
            fmt = FORMATS.get(p.suffix.lower())
            if fmt:
                raw = z.read(i)
                checked_geometry(fmt, raw)
                if any(marker in raw for marker in BAD):
                    raise ValueError("private geometry reference; do not distribute")
                group = str(p.parent)
                if name.endswith("transfer_geometry_data"):
                    group = "assembly"
                groups[group].append(
                    {
                        "name": i.filename,
                        "format": fmt,
                        "size": len(raw),
                        "sha256": sha(raw),
                        "compressed_size": i.compress_size,
                    }
                )
        # First ensure a genuine actual CAD/mesh representation per original generated group.
        total = 0
        for _group, entries in sorted(groups.items()):
            actual = [e for e in entries if e["format"] in {"step", "stl", "msh", "glb"}]
            if not actual:
                continue
            best = min(
                actual, key=lambda e: (e["format"] != "step", e["compressed_size"], e["name"])
            )
            selected.append(best)
            if best["sha256"] not in aliases:
                aliases[best["sha256"]] = best["name"]
                total += best["compressed_size"]
        if total > budget:
            raise ValueError("one exact geometry per group exceeds compact CAD budget")
        # Original alternate formats are included if they fit; same bytes are not duplicated.
        for e in sorted(
            [e for g in groups.values() for e in g],
            key=lambda e: (e["format"] == "msh", e["compressed_size"], e["name"]),
        ):
            if e in selected:
                continue
            cost = 0 if e["sha256"] in aliases else e["compressed_size"]
            if total + cost <= budget:
                selected.append(e)
                total += cost
                aliases.setdefault(e["sha256"], e["name"])
            else:
                omitted.append(
                    {
                        "name": e["name"],
                        "size": e["size"],
                        "sha256": e["sha256"],
                        "reason": "original alternate CAD/mesh format staged privately; compact CAD budget",
                    }
                )
        with zipfile.ZipFile(d / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as outzip:
            written = set()
            for e in selected:
                row = {k: v for k, v in e.items() if k not in {"format", "compressed_size"}}
                stored = aliases[e["sha256"]]
                if stored != e["name"]:
                    row["stored_name"] = stored
                if stored not in written:
                    raw = z.read(stored)
                    if sha(raw) != e["sha256"]:
                        raise ValueError("canonical geometry alias digest mismatch")
                    zi = zipfile.ZipInfo(stored, date_time=(2026, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    outzip.writestr(zi, raw)
                    written.add(stored)
                members.append(row)
            # Actual non-sensitive generated CAD checks/metadata and native CHT numeric CSV.
            for i in z.infolist():
                if i.is_dir() or i.filename in {x["name"] for x in selected}:
                    continue
                p = Path(i.filename)
                if p.suffix.lower() not in {".json", ".csv"} or p.name not in {
                    "metrics.csv",
                    "check.json",
                    "report.json",
                    "inspection.json",
                    "parts.json",
                    "ledger.json",
                    "profile.csv",
                    "interface.csv",
                    "replay.json",
                }:
                    continue
                raw = z.read(i)
                if any(x in raw for x in BAD) or len(raw) > 200000:
                    omitted.append(
                        {
                            "name": i.filename,
                            "size": len(raw),
                            "sha256": sha(raw),
                            "reason": "original metadata private or oversized",
                        }
                    )
                    continue
                zi = zipfile.ZipInfo(i.filename, date_time=(2026, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                outzip.writestr(zi, raw)
                members.append({"name": i.filename, "size": len(raw), "sha256": sha(raw)})
        seen = {e["name"] for e in members} | {e["name"] for e in omitted}
        for i in z.infolist():
            if i.is_dir() or i.filename in seen:
                continue
            raw = z.read(i)
            omitted.append(
                {
                    "name": i.filename,
                    "size": len(raw),
                    "sha256": sha(raw),
                    "reason": "original source document, raw result, render or ancillary member staged privately",
                }
            )
        selected_names = {e["name"] for e in selected}
        all_groups = []
        for j, (group, entries) in enumerate(sorted(groups.items())):
            formats = {e["format"]: e["name"] for e in entries if e["name"] in selected_names}
            if formats:
                key = (
                    "archived_"
                    + name.removeprefix("campaign_native_").removesuffix("_geometry_data")
                    + "_"
                    + re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_")
                )
                archive[key] = {
                    "title": group.replace("/", " / ") + " (archived original CAD)",
                    "category": "civil",
                    "description": "Original generated CAD or numerical mesh; not fabrication validation.",
                    "geometry_status": "original_generated_formats_only",
                    "source": f"{REPO}/pull/{pr}",
                    "dataset": name,
                    "files": formats,
                    "license": "apache-2.0",
                    "procedural_build": False,
                    "native_counts": {
                        "format_count": len(formats),
                        "original_format_count": len(entries),
                    },
                    "dimensions_m": {},
                }
            all_groups.append((j, len(entries), len(formats), sum(e["size"] for e in entries)))
    scope = {
        "kind": "compact_original_cad_evidence",
        "original_index_sha256": source_digest,
        "original_member_count": len(members) + len(omitted),
        "distributed_member_count": len(members),
        "private_staged_member_count": len(omitted),
        "private_staged_member_bytes": sum(x["size"] for x in omitted),
        "full_original_evidence_available": False,
        "raw_originals_retained_privately": True,
    }
    dump(
        d / "evidence.json",
        {
            "schema": "pinneapple.native_cad_archive/1",
            "source_archive_sha256": source_digest,
            "source_pr": f"{REPO}/pull/{pr}",
            "source_commit": commit,
            "members": members,
            "compact_distribution": scope,
            "compact_omitted_members": omitted,
            "model_generated": False,
            "publication_blockers": [],
        },
    )
    a = np.array(all_groups, dtype=np.int64)
    np.savez_compressed(
        d / "data.npz",
        archive__group_index=a[:, 0],
        archive__original_formats=a[:, 1],
        archive__distributed_formats=a[:, 2],
        archive__original_geometry_bytes=a[:, 3],
    )
    columns = {
        k: {
            "unit": "bytes" if k.endswith("bytes") else "1",
            "dtype": "int64",
            "description": "Derived inventory of original geometry archive; not simulation labels",
        }
        for k in [
            "group_index",
            "original_formats",
            "distributed_formats",
            "original_geometry_bytes",
        ]
    }
    manifest["datasets"][name] = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_commit": commit,
        "source_pr": f"{REPO}/pull/{pr}",
        "title": "Original generic CAD research archive",
        "description": "Generated actual geometry and archived checks; compact native evidence; no trained model.",
        "license": "apache-2.0",
        "source": f"{REPO}/pull/{pr}",
        "citation": f"{REPO}/pull/{pr}",
        "verification": "Exact original bytes and recorded checks, no production qualification",
        "experimental": True,
        "tabular": False,
        "publication_blockers": [],
        "native_evidence_scope": scope,
        "tags": ["geometry", "native campaign", "experimental"],
        "hf_repo": "PINNeAPPle-Labs/" + name.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "archive": {
                "n": len(all_groups),
                "description": "Geometry archive inventory, not a training split",
            }
        },
        "split_rule": "One row per original generated geometry group; no learned model or labels.",
        "columns": columns,
        "files": {
            p.name: {"sha256": sha(p.read_bytes()), "size": p.stat().st_size} for p in d.iterdir()
        },
    }
    dump(manifest_path, manifest)
    dump(gp, archive)
    print(
        name,
        len(groups),
        "geometry groups;",
        len(selected),
        "actual formats distributed;",
        len(omitted),
        "original members staged",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("pr", type=int)
    p.add_argument("commit")
    p.add_argument("--budget", type=int, default=3000000)
    a = p.parse_args()
    stage(a.source, a.out, a.name, a.pr, a.commit, a.budget)
