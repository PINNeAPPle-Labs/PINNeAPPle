"""Create an explicitly partial, digest-deduplicated evidence stage for oversized research cases.

Checkpoints and complete normalized train/validation/locked arrays are unchanged.
Preserve all source manifests and per-case provenance, then select actual native
geometry/mesh/config/field evidence deterministically under an original-byte budget.
Every non-distributed member retains its original digest and size in the ledger.
The original full stage and its authorized source archives are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

from publish_campaign_stage import plan

SOURCE_METADATA = {
    "native_manifest.json",
    "industrial_summary.json",
    "summary.json",
    "locked_veriphysics.json",
    "dataset/manifest.json",
    "model/card.json",
    "model/industrial_veriphysics.json",
    "configuration.json",
    "dataset_audit.json",
    "source_archive_provenance.json",
}
GEOMETRY = (
    ".obj",
    ".stl",
    ".stp",
    ".step",
    ".scad",
    ".msh",
    ".vtk",
    ".vtu",
    ".ply",
    ".inp",
    ".egrid",
    ".data",
)
PREFERRED_NATIVE_NAMES = {
    "geometry.npz",
    "points",
    "faces",
    "owner",
    "neighbour",
    "boundary",
    "nodes.csv",
    "elements.csv",
    "mesh.json",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def spec(path):
    raw = path.read_bytes()
    return {"size": len(raw), "sha256": digest(raw)}


def priority(name):
    p = Path(name)
    if name in SOURCE_METADATA:
        return 0
    if name.startswith("native/") and (
        p.name in PREFERRED_NATIVE_NAMES or p.suffix.lower() in GEOMETRY
    ):
        return 1
    if name.startswith("native/") and (
        p.suffix.lower() == ".json"
        or p.name
        in {"blockMeshDict", "controlDict", "fvSchemes", "fvSolution", "transportProperties"}
    ):
        return 2
    if name.startswith("native/") and (
        p.name in {"native_fields.npz", "lpm_fields.npz"} or p.suffix.lower() == ".frd"
    ):
        return 3
    if name.startswith(
        ("study/", "convergence/", "convergence_scaled/", "inverse/", "inverse_final/")
    ) and p.suffix.lower() in {".json", ".csv"}:
        return 4
    if name.startswith("native/") and p.suffix.lower() in {".log", ".dat", ".prt", ".dbg"}:
        return 5
    return 6


def priority_key(name: str, geometry_first: bool = False):
    base = priority(name)
    if not geometry_first or base == 0:
        return base, name
    p = Path(name)
    # High-resolution studies: prioritize distinct genuine numerical mesh
    # arrays, lightweight per-design provenance and actual native fields
    # before redundant bulky visualization surfaces or solver text decks.
    if name.startswith("native/") and (p.name == "geometry.npz" or p.suffix.lower() == ".egrid"):
        return 1, name
    if name.startswith("native/") and p.name in {
        "provenance.json",
        "independent_audit.json",
        "run.json",
    }:
        return 2, name
    if name.startswith("study/") and p.suffix == ".json":
        return 2, name
    if name.startswith("native/") and p.name in {"native_fields.npz", "lpm_fields.npz"}:
        return 3, name
    return base + 4, name


def compact(stage: Path, out: Path, budget: int, geometry_first: bool = False):
    if out.exists() or budget < 1:
        raise ValueError("new output and positive original-member byte budget required")
    m, _ = plan(stage)
    for kind, entries in m.items():
        for name, e in entries.items():
            src = stage / "assets" / kind / name
            dst = out / "assets" / kind / name
            dst.mkdir(parents=True)
            if kind == "models":
                for f in e["files"]:
                    os.link(src / f, dst / f)
                continue
            index = json.loads((src / "evidence.json").read_text())
            original_index_sha = e["files"]["evidence.json"]["sha256"]
            members = index["members"]
            selected = []
            omitted = []
            canonical = {}
            total = 0
            # Deterministic metadata and geometry prioritization, never accuracy/result selection.
            for member in sorted(members, key=lambda x: priority_key(x["name"], geometry_first)):
                p = priority(member["name"])
                h = member["sha256"]
                if p == 6:
                    omitted.append(
                        {
                            **member,
                            "reason": "original full evidence staged privately; compact distribution omits ancillary/raw member",
                        }
                    )
                    continue
                if h in canonical and canonical[h]["size"] == member["size"] and p > 0:
                    ref = canonical[h]
                    selected.append(
                        {**member, "stored_name": ref["name"], "archive": ref["archive"]}
                    )
                    continue
                if p > 0 and total + member["size"] > budget:
                    omitted.append(
                        {
                            **member,
                            "reason": "original full evidence staged privately; compact distribution byte budget",
                        }
                    )
                    continue
                if p == 0 and total + member["size"] > budget:
                    raise ValueError(
                        "mandatory original metadata/provenance exceeds requested compact budget"
                    )
                with zipfile.ZipFile(src / member.get("archive", "evidence.zip")) as z:
                    raw = z.read(member["name"])
                if len(raw) != member["size"] or digest(raw) != h:
                    raise ValueError("original member digest differs from verified staging index")
                # Separate archives with bounded target size, except an individual larger native file.
                if not canonical or total // 650_000 != (total + member["size"]) // 650_000:
                    archive = f"evidence-essential-{len(canonical):04d}.zip"
                else:
                    archive = next(reversed(canonical.values()))["archive"]
                path = dst / archive
                with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as z:
                    zi = zipfile.ZipInfo(member["name"], date_time=(2026, 1, 1, 0, 0, 0))
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(zi, raw)
                row = {**member, "archive": archive}
                selected.append(row)
                canonical[h] = row
                total += len(raw)
            filtered = {r["name"] for r in selected}
            blockers = [b for b in index.get("publication_blockers", []) if b["name"] in filtered]
            scope = {
                "kind": "compact_original_evidence",
                "original_index_sha256": original_index_sha,
                "original_member_count": len(members),
                "distributed_member_count": len(selected),
                "distinct_distributed_members": len(canonical),
                "private_staged_member_count": len(omitted),
                "private_staged_member_bytes": sum(x["size"] for x in omitted),
                "original_byte_budget": budget,
                "distributed_original_payload_bytes": total,
                "full_original_evidence_available": False,
                "raw_originals_retained_privately": True,
            }
            index.update(
                members=selected,
                compact_distribution=scope,
                compact_omitted_members=omitted,
                publication_blockers=blockers,
            )
            (dst / "evidence.json").write_text(
                json.dumps(index, indent=1, ensure_ascii=False) + "\n"
            )
            fs = {}
            for f, old in e["files"].items():
                if f == "evidence.json" or f.endswith(".zip"):
                    continue
                os.link(src / f, dst / f)
                fs[f] = old
            fs["evidence.json"] = spec(dst / "evidence.json")
            for f in dst.glob("*.zip"):
                fs[f.name] = spec(f)
            e.update(files=fs, publication_blockers=blockers, native_evidence_scope=scope)
            print(name, len(selected), len(omitted), total, flush=True)
    (out / "manifest.fragment.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--max-native-bytes", type=int, default=6_000_000)
    p.add_argument(
        "--geometry-first",
        action="store_true",
        help="Prioritize all original numerical geometries and their provenance before bulky duplicate mesh exports",
    )
    a = p.parse_args()
    compact(a.stage, a.out, a.max_native_bytes, a.geometry_first)
