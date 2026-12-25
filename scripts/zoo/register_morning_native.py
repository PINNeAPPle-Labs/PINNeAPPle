"""Recover and register only the two actual immutable December 25 evidence batches."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from pinneapple_hub.zoo import _artifacts as art

RAW = "https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle"
BATCHES = {
    "df600903230b9a0dbffee0fa2c6d705f115f60eb": (
        "morning_20261225_native.json",
        "f2719dc99994438bf4b5e14cb042168acd6a0635af02ff4ff809f6c80a907e3c",
    ),
    "606c361f07b2520d9e2d5f786e7f55dbc40a7e7b": (
        "morning_20261225_jax_gridap.json",
        "87b9204da14b8581efb264e28673a6c2af23caaa7df73d726d9defe4d9765fa9",
    ),
}


def register(catalogue: Path, cache: Path):
    manifest = json.loads(catalogue.read_text())
    tasks = []
    for commit, (name, digest) in BATCHES.items():
        with urlopen(f"{RAW}/{commit}/artifact_manifests/{name}", timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Pinned manifest digest mismatch")
        pending = json.loads(raw)
        assert not pending["models"]
        for key, e in pending["datasets"].items():
            assert key not in manifest["datasets"]
            assert e["research_only"] and not e["production_approved"]
            for fn, fs in e["files"].items():
                assert Path(fn).name == fn
                parts = fs.pop("pending_parts")
                assert all(p["path"].startswith(f"assets/datasets/{key}/{fn}.part") for p in parts)
                fs["source_parts"] = [
                    {"url": f"{RAW}/{commit}/{p['path']}", "sha256": p["sha256"], "size": p["size"]}
                    for p in parts
                ]
                dst = cache / "datasets" / key / e["version"] / fn
                dst.parent.mkdir(parents=True, exist_ok=True)
                tasks.append((fs, dst))
            e.update(
                storage="github-raw", artifact_commit=commit, github_available=True, published=False
            )
            manifest["datasets"][key] = e

    def verify(task):
        fs, dst = task
        art._download_source_parts(fs["source_parts"], fs, dst)
        print("verified", dst, flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify, tasks))
    catalogue.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalogue", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    register(a.catalogue, a.cache)
