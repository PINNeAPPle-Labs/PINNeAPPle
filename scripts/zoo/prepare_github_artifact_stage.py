"""Prepare public-safe, immutable GitHub raw artifact parts from a privately validated stage.

No upload here. An authorized maintainer commits parts on the dedicated artifact branch, then the
finalize mode anonymously verifies every part and assembled file before emitting a public fragment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from publish_campaign_stage import plan

PART = 550_000
SENSITIVE = (b"/workspace/", b"/home/agent/", b"/opt/codex", b"libfile_", b"HF_TOKEN", b"Authorization:", b"ghp_")
LOCATOR = re.compile(rb"/(?:workspace/|home/agent/|opt/codex/)[^\s\"'<>;,]+")
RAW = "https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def copy_public(stage: Path, out: Path):
    fragment, _ = plan(stage)
    output = out / "public"
    output.mkdir(parents=True, exist_ok=True)
    for kind in ("models", "datasets"):
        for name, ent in fragment[kind].items():
            src = stage / "assets" / kind / name
            dest = output / kind / name
            dest.mkdir(parents=True, exist_ok=True)
            for fn in ent["files"]:
                shutil.copyfile(src / fn, dest / fn)
            if kind == "models":
                continue
            index_path = dest / "evidence.json"
            index = json.loads(index_path.read_text())
            blockers = {r["name"] for r in index.get("publication_blockers", [])}
            if blockers != {r["name"] for r in ent.get("publication_blockers", [])}:
                raise ValueError("private stage blockers disagree")
            by_archive = {}
            for member in index["members"]:
                by_archive.setdefault(member.get("archive", "evidence.zip"), []).append(member)
            # Older private stages only scanned common text suffixes, omitting native OPM
            # .DBG and .PRT reports. Recheck all verified archive bytes before distribution.
            for archive, members in by_archive.items():
                with zipfile.ZipFile(src / archive) as original:
                    for member in members:
                        n = member["name"]
                        raw = original.read(member.get("stored_name", n))
                        if any(marker in raw for marker in SENSITIVE):
                            if not n.lower().endswith((".log", ".json", ".dbg", ".prt")):
                                raise ValueError("unreviewed non-public artifact; not eligible for GitHub")
                            raw.decode("utf-8", errors="strict")
                            blockers.add(n)
            transformed, omitted, new_members = [], list(index.get("omitted", [])), []
            for archive, members in by_archive.items():
                if not any(m["name"] in blockers for m in members):
                    with zipfile.ZipFile(src / archive) as original:
                        for member in members:
                            raw = original.read(member.get("stored_name", member["name"]))
                            if sha(raw) != member["sha256"] or len(raw) != member["size"]:
                                raise ValueError("original archive member hash mismatch")
                            if any(marker in raw for marker in SENSITIVE):
                                raise ValueError("unreviewed non-public artifact; not eligible for GitHub")
                            new_members.append(member)
                    continue
                with zipfile.ZipFile(src / archive) as original, zipfile.ZipFile(dest / archive, "w", zipfile.ZIP_DEFLATED) as public:
                    for member in members:
                        n = member["name"]
                        raw = original.read(member.get("stored_name", n))
                        if sha(raw) != member["sha256"] or len(raw) != member["size"]:
                            raise ValueError("original archive member hash mismatch")
                        derived = dict(member)
                        if any(marker in raw for marker in SENSITIVE):
                            if n not in blockers or not n.lower().endswith((".log", ".json", ".dbg", ".prt")):
                                raise ValueError("unreviewed non-public artifact; not eligible for GitHub")
                            if any(marker in raw for marker in SENSITIVE[3:]):
                                raise ValueError("potential secret, manual review required; not eligible for automatic redaction")
                            redacted = LOCATOR.sub(b"[RUNTIME_LOCATOR_REDACTED]", raw)
                            if redacted == raw or any(marker in redacted for marker in SENSITIVE):
                                raise ValueError("runtime locator remains after redaction")
                            if n.endswith(".json"):
                                json.loads(raw)
                                json.loads(redacted)
                            suffix = ".public.json" if n.endswith(".json") else ".public.txt"
                            derived = {**member, "name": n + suffix, "sha256": sha(redacted),
                                       "size": len(redacted), "original_name": n, "original_sha256": sha(raw),
                                       "transform": "runtime path redaction; byte-distinct public derivative"}
                            derived.pop("stored_name", None)
                            transformed.append({"original_name": n, "original_sha256": sha(raw),
                                                "derived_name": derived["name"], "derived_sha256": derived["sha256"],
                                                "transform": derived["transform"]})
                            omitted.append({"name": n, "sha256": sha(raw), "reason":"original remains private"})
                            raw = redacted
                        zi = zipfile.ZipInfo(derived["name"], date_time=(2026, 1, 1, 0, 0, 0))
                        zi.compress_type = zipfile.ZIP_DEFLATED
                        if "stored_name" in derived:
                            # Binary alias refers to the same verified physical archive member.
                            zi.filename = derived["stored_name"]
                        if zi.filename not in public.namelist():
                            public.writestr(zi, raw)
                        new_members.append(derived)
            if blockers != {r["original_name"] for r in transformed}:
                raise ValueError("required transformation set is incomplete")
            index.update(members=new_members, omitted=omitted, publication_blockers=[],
                         redaction_transformations=transformed)
            dump(index_path, index)
            ent["publication_blockers"] = []
            ent["redacted_log_derivatives"] = len(transformed)

    for kind in ("models","datasets"):
        for name, ent in fragment[kind].items():
            for fn, fs in ent["files"].items():
                p = output/kind/name/fn
                raw = p.read_bytes()
                if any(marker in raw for marker in SENSITIVE) and not fn.endswith(".zip"):
                    if fn != "model_card.json" or any(marker in raw for marker in SENSITIVE[3:]):
                        raise ValueError("potential runtime-local content in direct artifact")
                    original_sha = sha(raw)
                    raw = LOCATOR.sub(b"[RUNTIME_LOCATOR_REDACTED]", raw)
                    json.loads(raw)
                    if any(marker in raw for marker in SENSITIVE):
                        raise ValueError("runtime locator remains in generated model card")
                    p.write_bytes(raw)
                    fs.update(original_private_sha256=original_sha, transformation="runtime path redaction in generated model card")
                fs.update(sha256=sha(raw),size=len(raw))
                pending = []
                for i, start in enumerate(range(0,len(raw),PART)):
                    part = raw[start:start+PART]
                    rel = Path("assets")/kind/name/f"{fn}.part{i:04d}"
                    dest = out/"parts"/rel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(part)
                    pending.append({"path":rel.as_posix(),"sha256":sha(part),"size":len(part)})
                fs["pending_parts"] = pending
    dump(out/"manifest.pending.json",fragment)
    return fragment


def finalize(out: Path, commit: str):
    if not re.fullmatch(r"[0-9a-f]{40}",commit):
        raise ValueError("use exact 40-hex published artifact commit SHA")
    from pinneapple_hub.zoo import _artifacts as art
    fragment=json.loads((out/"manifest.pending.json").read_text())
    from concurrent.futures import ThreadPoolExecutor

    with tempfile.TemporaryDirectory() as work:
        tasks = []
        for kind in ("models", "datasets"):
            for name, ent in fragment[kind].items():
                for fn, fs in ent["files"].items():
                    pending = fs.pop("pending_parts")
                    fs["source_parts"] = [{"url": f"{RAW}/{commit}/{p['path']}", "sha256": p["sha256"],
                                           "size": p["size"]} for p in pending]
                    dst = Path(work) / kind / name / fn
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tasks.append((fs, dst))
        def verify(task):
            fs, dst = task
            art._download_source_parts(fs["source_parts"], fs, dst)
            dst.unlink()
            print("verified", dst.name, fs["size"], flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(verify, tasks))
        for kind in ("models", "datasets"):
            for ent in fragment[kind].values():
                ent.update(storage="github-raw", artifact_commit=commit, github_available=True, published=False)
    dump(out/"manifest.verified-github.json",fragment)
    return fragment


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--finalize",help="actual published 40-hex artifact commit, verified anonymously")
    a=p.parse_args()
    if a.finalize:
        f=finalize(a.out,a.finalize)
    else:
        f=copy_public(a.stage,a.out)
    print("models",len(f["models"]),"datasets",len(f["datasets"]),
          "bytes",sum(x["size"] for kind in f.values() for e in kind.values() for x in e["files"].values()))
