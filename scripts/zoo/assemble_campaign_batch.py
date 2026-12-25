"""Select verified private staging entries for an immutable public artifact batch.

Selection and deduplication do not imply registration or publication. Run
prepare_github_artifact_stage.py, upload the exact resulting Git tree, then
anonymously finalize before adding any entry to the catalogue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from publish_campaign_stage import plan


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def assemble(stages, output, names, catalogue):
    registered = json.loads(catalogue.read_text())
    out = {"models": {}, "datasets": {}}
    selected = set(names)
    if output.exists():
        raise ValueError("destination must be new")
    for stage in stages:
        manifest, _ = plan(stage)
        for kind, entries in manifest.items():
            for name, ent in entries.items():
                if name not in selected and (kind != "datasets" or name.removesuffix("_data") not in selected):
                    continue
                if name in registered[kind]:
                    raise ValueError(f"already registered: {name}")
                if name in out[kind]:
                    if out[kind][name] != ent:
                        raise ValueError(f"conflicting staged entry: {name}")
                    continue
                out[kind][name] = ent
                for filename, spec in ent["files"].items():
                    source = stage/"assets"/kind/name/filename
                    target = output/"assets"/kind/name/filename
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if source.stat().st_size != spec["size"] or sha(source) != spec["sha256"]:
                        raise ValueError(f"staging digest mismatch: {name}/{filename}")
                    os.link(source,target)
    missing = selected - set(out["models"]) - set(out["datasets"])
    if missing:
        raise ValueError(f"selected entries not found: {sorted(missing)}")
    for name, entry in out["models"].items():
        if entry["dataset"] not in out["datasets"]:
            raise ValueError(f"checkpoint without its original dataset: {name}")
    output.mkdir(parents=True,exist_ok=True)
    (output/"manifest.fragment.json").write_text(json.dumps(out,indent=1,ensure_ascii=False)+"\n")
    count = sum(len(e) for e in out.values())
    total = sum(spec["size"] for entries in out.values() for entry in entries.values() for spec in entry["files"].values())
    print(count, "entries", total, "verified staged bytes")
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage",action="append",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--catalogue",required=True,type=Path)
    p.add_argument("names",nargs="+")
    a=p.parse_args()
    assemble(a.stage,a.out,a.names,a.catalogue)
