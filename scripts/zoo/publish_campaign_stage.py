"""Verify a staged research bundle and prepare the official PINNeAPPle-Labs Hugging Face upload.

Default is read-only and offline. Upload is opt-in, requires the official organization's authorized
HF_TOKEN, and writes only a verified manifest fragment after anonymous post-upload SHA checks.
Never modifies the repository catalogue or promotes a rejected model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path


def plan(stage: Path):
    fragment = json.loads((stage / "manifest.fragment.json").read_text())
    items = []
    for kind in ("models", "datasets"):
        for name, ent in fragment[kind].items():
            if not name.startswith("campaign_") or not ent.get("research_only") or ent.get("published"):
                raise ValueError("expected a staged unpublished research campaign")
            if (ent["repo_type"] != ("model" if kind=="models" else "dataset")
                or ent["hf_repo"] != "PINNeAPPle-Labs/" + name.replace("_","-")
                or ent["revision"] != "v" + ent["version"]):
                raise ValueError("only the configured official PINNeAPPle-Labs campaign namespace is allowed")
            files = {}
            for fn, fs in ent["files"].items():
                if Path(fn).name != fn:
                    raise ValueError("invalid staged filename")
                p = stage / "assets" / kind / name / fn
                if p.stat().st_size != fs["size"] or hashlib.sha256(p.read_bytes()).hexdigest() != fs["sha256"]:
                    raise ValueError(f"staged SHA-256 mismatch: {name}/{fn}")
                files[fn] = p
            if kind == "datasets":
                index = json.loads(files["evidence.json"].read_text())
                if index.get("publication_blockers", []) != ent.get("publication_blockers", []):
                    raise ValueError("staged evidence and manifest publication blockers disagree")
            verdict = ent.get("trust_decision", "not independently qualified")
            readme = ("---\nlicense: apache-2.0\ntags:\n- experimental\n- research-only\n---\n"
                      f"# {name}\n\nOriginal numerical research campaign; not production approved. "
                      f"Original trust decision: {verdict}.\n\nSource: {ent['source_pr']}\n"
                      "\nOriginal SHA-256 is recorded in the PINNeAPPle zoo manifest. "
                      "No independently qualified physical or deployment claim.\n")
            items.append({"kind":kind,"name":name,"repo":ent["hf_repo"],"repo_type":ent["repo_type"],
                          "revision":ent["revision"],"files":files,"derived":{},"readme":readme,
                          "hub_only":True,"source":"staged-original"})
    return fragment, items


def verify_anonymous(fragment, items):
    """Do not trust a successful upload response: re-download every tagged original file without a token."""
    for item in items:
        ent = fragment[item["kind"]][item["name"]]
        prefix = "datasets/" if item["repo_type"] == "dataset" else ""
        for fn, fs in ent["files"].items():
            url = f"https://huggingface.co/{prefix}{item['repo']}/resolve/{item['revision']}/{fn}"
            h, size = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=120) as response:
                while block := response.read(1 << 20):
                    h.update(block)
                    size += len(block)
            if size != fs["size"] or h.hexdigest() != fs["sha256"]:
                raise ValueError(f"anonymous verification failed: {url}")
    for item in items:
        fragment[item["kind"]][item["name"]]["published"] = True
    return fragment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",type=Path)
    parser.add_argument("--publish",action="store_true",help="explicitly authorize actual public Hub upload")
    args = parser.parse_args()
    fragment, items = plan(args.stage)
    for item in items:
        print(item["kind"],item["name"],len(item["files"]),"files",sum(p.stat().st_size for p in item["files"].values()),"bytes")
    blockers = [(name, len(ent.get("publication_blockers", [])))
                for name, ent in fragment["datasets"].items() if ent.get("publication_blockers")]
    if blockers:
        print("Private runtime-local artifacts require public redaction review:", blockers)
    if not args.publish:
        print("Verified staged bytes only; not published or registered.")
        return
    if blockers:
        raise SystemExit("Public upload refused until original runtime-local artifacts have been reviewed")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("No authorized HF_TOKEN configured; no upload was attempted")
    from pinneapple_hub.zoo.publish import publish
    if publish(items,token):
        raise SystemExit("Upload failed; unpublished fragment remains unchanged")
    published = verify_anonymous(fragment,items)
    (args.stage/"manifest.verified.json").write_text(json.dumps(published,indent=1)+"\n")
    print("All tagged files anonymously verified; review manifest.verified.json before registry integration.")


if __name__=="__main__":
    main()
