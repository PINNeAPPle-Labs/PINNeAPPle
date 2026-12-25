"""Register a finalized public GitHub research batch and bundle only small model metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


def register(verified, catalogue, cache=None):
    fragment=json.loads((verified/"manifest.verified-github.json").read_text())
    manifest=json.loads(catalogue.read_text())
    assets=catalogue.parent/"assets"
    for kind, entries in fragment.items():
        for name, entry in entries.items():
            if name in manifest[kind]:
                raise ValueError(f"already registered: {name}")
            if (entry["storage"]!="github-raw" or not entry["github_available"] or entry["published"]
                    or not entry["research_only"] or not re.fullmatch(r"[0-9a-f]{40}",entry["artifact_commit"])):
                raise ValueError("a verified immutable research distribution is required")
            if kind=="models" and (entry["trust_decision"] not in {"REJECT","REVIEW"} or entry["production_approved"]):
                raise ValueError("research result must not be promoted")
            for fn,spec in entry["files"].items():
                source=verified/"public"/kind/name/fn
                if Path(fn).name != fn or not spec["source_parts"] or not all(
                    f"/{entry['artifact_commit']}/assets/{kind}/{name}/" in p["url"] for p in spec["source_parts"]
                ):
                    raise ValueError("unexpected public artifact part path")
                raw=source.read_bytes()
                if len(raw)!=spec["size"] or hashlib.sha256(raw).hexdigest()!=spec["sha256"]:
                    raise ValueError("verified public file differs from manifest")
                if kind=="models" and fn in {"config.json","model_card.json"}:
                    dst=assets/kind/name/fn
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source,dst)
                    spec["bundled"]=f"{kind}/{name}/{fn}"
                elif cache:
                    # Seed local reproducibility checks with independently anonymously
                    # verified public bytes, not an unverified source archive.
                    dst=cache/kind/name/entry["version"]/fn
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source,dst)
            manifest[kind][name]=entry
    catalogue.write_text(json.dumps(manifest,indent=1,ensure_ascii=False)+"\n")
    print(len(manifest["models"]),"models",len(manifest["datasets"]),"datasets")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("verified",type=Path)
    p.add_argument("catalogue",type=Path)
    p.add_argument("--seed-verified-cache",type=Path)
    a=p.parse_args()
    register(a.verified,a.catalogue,a.seed_verified_cache)
