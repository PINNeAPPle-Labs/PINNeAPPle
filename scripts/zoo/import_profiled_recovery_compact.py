"""Strict source reconciliation for the profiled civil coupon recovery."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

import import_campaign as imp

SENSITIVE = (
    b"/workspace/",
    b"/home/agent/",
    b"/opt/codex",
    b"libfile_",
    b"HF_TOKEN",
    b"Authorization:",
    b"ghp_",
)
LOCATOR = re.compile(rb"/(?:workspace/|home/agent/|opt/codex/)[^\s\"\'<>;,]+")


def assemble(inputs, out):
    a = imp.ArchiveMembers()
    z = zipfile.ZipFile(inputs / "compact094.zip")
    a.handles.append(z)
    final_manifest = z.read("campaign/native_manifest.json")
    nm = json.loads(final_manifest)
    needed = {
        r["native_dir"] + "/" + n: v for r in nm["cases"].values() for n, v in r["files"].items()
    }
    if len(nm["cases"]) != 16:
        raise ValueError("incomplete final native manifest")
    for i in z.infolist():
        if (
            not i.is_dir()
            and i.filename.startswith("campaign/")
            and not i.filename.startswith("campaign/visualization/")
        ):
            a.members[i.filename.removeprefix("campaign/")] = (z, i)
    snapshots = []
    failed = []
    matched = {}
    for p in sorted(inputs.glob("native094*.zip")):
        zz = zipfile.ZipFile(p)
        a.handles.append(zz)
        for i in zz.infolist():
            if i.is_dir():
                continue
            n = i.filename
            if n.endswith("native_manifest.json"):
                raw = zz.read(i)
                snapshots.append(
                    {
                        "archive": p.name,
                        "sha256": imp.sha(raw),
                        "cases": len(json.loads(raw).get("cases", {})),
                    }
                )
                continue
            if "/native/" not in n:
                continue
            key = "native/" + n.split("/native/", 1)[1]
            if key.startswith("native/custom-0000012/") and p.name != "native094_case12_final.zip":
                raw = zz.read(i)
                failed.append(
                    {
                        "archive": p.name,
                        "member": n,
                        "sha256": imp.sha(raw),
                        "size": len(raw),
                        "scope": "superseded original failed case 12; excluded from training",
                    }
                )
                continue
            if key not in needed or i.file_size != needed[key]["bytes"] or key in matched:
                raise ValueError("unmatched or duplicate final source native member " + key)
            a.members[key] = (zz, i)
            matched[key] = {
                "archive": p.name,
                "member": n,
                "sha256": needed[key]["sha256"],
                "size": needed[key]["bytes"],
            }
    if set(matched) != set(needed):
        raise ValueError("missing required final native source")
    origins = {
        p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
        for p in inputs.glob("*.zip")
    }
    recovery = []
    metadata = {}
    retry_records = []

    def retain(n, raw, archive):
        spec = {
            "original_archive": archive,
            "original_member": n,
            "original_sha256": imp.sha(raw),
            "original_size": len(raw),
        }
        if any(s in raw for s in SENSITIVE):
            if any(s in raw for s in SENSITIVE[3:]):
                raise ValueError("unexpected secret in source metadata")
            clean = LOCATOR.sub(b"[RUNTIME_LOCATOR_REDACTED]", raw)
            if any(s in clean for s in SENSITIVE):
                raise ValueError("private locator remains")
            if n.endswith(".json"):
                json.loads(clean)
            q = (
                "study/recovery/"
                + archive.removesuffix(".zip")
                + "/"
                + n
                + (".public.json" if n.endswith(".json") else ".public.txt")
            )
            spec.update(
                public_member=q, public_sha256=imp.sha(clean), transform="runtime locator redaction"
            )
            metadata[q] = clean
        else:
            q = "study/recovery/" + archive.removesuffix(".zip") + "/" + n
            metadata[q] = raw
            spec.update(public_member=q, public_sha256=imp.sha(raw), transform="none")
        recovery.append(spec)

    with zipfile.ZipFile(inputs / "evidence094.zip") as ev:
        metadata["study/study.json"] = ev.read("study/study.json")
        for n in (
            "generation.log",
            "generation-final.log",
            "recovery-first-error.log",
            "retry.log",
            "study_recovery.log",
        ):
            raw = ev.read(n)
            retain(n, raw, "evidence094.zip")
            if n == "retry.log":
                retry_records = [
                    ast.literal_eval(line) for line in raw.decode().splitlines() if line.strip()
                ]
            if (
                n == "generation.log"
                and b"native profile coupon compression/free unload/plasticity screen failed"
                not in raw
            ):
                raise ValueError("missing original failed run evidence")
    if [x["increment"] for x in retry_records] != [0.0125, 0.00625]:
        raise ValueError("missing two original retry records")
    for p in sorted(inputs.glob("retry094*.zip")):
        with zipfile.ZipFile(p) as zz:
            for i in zz.infolist():
                if not i.is_dir() and i.filename.endswith("/provenance.json"):
                    retain(i.filename, zz.read(i), p.name)
    metadata["source_archive_provenance.json"] = json.dumps(
        {
            "source_archive_sha256": origins,
            "final_native_manifest_sha256": imp.sha(final_manifest),
            "matched_final_native_members": matched,
            "original_native_manifest_snapshots": snapshots,
            "superseded_initial_case12_original_members": failed,
            "recovery_metadata": recovery,
            "retry_original_metrics": retry_records,
            "scope": "All 16 final admitted native cases verified against final native manifest. Initial failed case12 and both fine retries separately preserved. No duplicate training labels; full raw originals retained privately.",
        },
        indent=1,
    ).encode()
    out.mkdir(parents=True, exist_ok=True)
    aux = out / "derived_metadata.zip"
    with zipfile.ZipFile(aux, "w", zipfile.ZIP_DEFLATED) as zz:
        for n, raw in metadata.items():
            zz.writestr(n, raw)
    zz = zipfile.ZipFile(aux)
    a.handles.append(zz)
    for i in zz.infolist():
        a.members[i.filename] = (zz, i)
    print(
        "matched references",
        len(matched),
        "failed records",
        len(failed),
        "retry records",
        len(retry_records),
        flush=True,
    )
    return a


def main(inputs, out, budget):
    a = assemble(inputs, out)
    prev = imp.read_archives
    try:
        imp.read_archives = lambda *args, **kwargs: a
        imp.register(
            sorted(inputs.glob("*.zip")),
            3938,
            "8f27f13193b2ca1469c2911875d0e51a7ab6c078",
            "632bfc640c5c8e7e397619ad281d313e360c64e5b04e0a0659866777ff73e672",
            "1.2.0",
            stage_dir=out,
            archive_prefix="campaign/",
            direct_compact_budget=budget,
        )
    finally:
        imp.read_archives = prev
        a.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--budget", type=int, default=18000000)
    a = p.parse_args()
    main(a.inputs, a.out, a.budget)
