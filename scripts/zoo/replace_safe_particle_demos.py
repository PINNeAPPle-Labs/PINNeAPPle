"""Replace mixed historical research catalogue reference with exact safe civil process evidence."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

NAME = "campaign_native_particle_methods_data"
SOURCE = "54089ceb18afe1474923621846c106dfa5b0b224"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3996"
EXPECTED = {
    "results/process_snapshots.npz": "d972098537a80b3142282d9cbd8c60bc793934928739fad33a97b07c2917483d",
    "results/process_checks.json": "2f66aadf1d6e4c6fa1b54e3eaa0c6acc354bc12537ac60e749d870f9b6c65b61",
    "results/process_snapshots.png": "7d08ec53c443e3c5bf50fed568c21be7ea385ea26798d7e61c993ff716ccb41e",
}


def replace(source, root):
    manifest = root / "manifest.json"
    m = json.loads(manifest.read_text())
    old = m["datasets"][NAME]
    assert old["source_pr"].endswith("/3847")
    target = root / "assets/datasets" / NAME
    with zipfile.ZipFile(source) as z:
        files = {k: z.read(k) for k in EXPECTED}
        assert all(sha(v) == EXPECTED[k] for k, v in files.items())
    d = arrays(files["results/process_snapshots.npz"])
    assert (
        set(d) == {"water", "beads"}
        and d["water"].shape == (11, 30, 2)
        and d["beads"].shape == (12, 12, 3)
    )
    assert all(np.isfinite(v).all() for v in d.values())
    r = json.loads(files["results/process_checks.json"])
    np.testing.assert_allclose(d["water"][0, :, 0].max(), r["water"]["initial_front_m"])
    np.testing.assert_allclose(d["water"][-1, :, 0].max(), r["water"]["final_front_m"])
    np.testing.assert_allclose(d["beads"][0, :, 1].mean(), r["beads"]["initial_com_height_m"])
    np.testing.assert_allclose(d["beads"][-1, :, 1].mean(), r["beads"]["final_com_height_m"])
    (target / "data.npz").unlink()
    np.savez_compressed(target / "data.npz", **{k + "__positions_m": v for k, v in d.items()})
    members = []
    with zipfile.ZipFile(target / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in files.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        target / "evidence.json",
        {
            "schema": "pinneapple.civil_particle_processes/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "source_archive_sha256": sha(source.read_bytes()),
            "original_process_sha256": EXPECTED,
            "source_scope": "Two stationary civilian water and granular bead processes; exact original arrays, checks and plot only. Code pinned by independently safe source PR; no additional mixed content.",
            "model_generated": False,
        },
    )
    specs = {
        f.name: {
            "sha256": sha(f.read_bytes()),
            "size": f.stat().st_size,
            "bundled": f.relative_to(root / "assets").as_posix(),
        }
        for f in target.iterdir()
    }
    m["datasets"][NAME] = {
        "version": "0.1.1",
        "revision": "v0.1.1",
        "published": False,
        "research_only": True,
        "title": "Native stationary civil particle process demonstrations",
        "description": "Exact original interacting water WCSPH and granular beads DEM stationary laboratory numerical trajectories, uncalibrated and qualitative, 30 water and 12 bead particles. No trained model.",
        "source": PR,
        "source_pr": PR,
        "source_commit": SOURCE,
        "license": "apache-2.0",
        "citation": PR,
        "verification": "Original numerical demonstration, not independent experimental qualification.",
        "experimental": True,
        "model_generated": False,
        "production_approved": False,
        "tabular": False,
        "tags": ["experimental", "civil", "no trained model"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "source_archive_sha256": sha(source.read_bytes()),
        "splits": {
            k: {"n": len(v), "description": "Exact original numerical snapshot array; no training"}
            for k, v in d.items()
        },
        "columns": {
            "positions_m": {
                "unit": "m",
                "dtype": str(d["water"].dtype),
                "description": "Original numerical particle positions; snapshot × particle × coordinate",
            }
        },
        "files": specs,
    }
    del m["datasets"]["campaign_native_educational_boris_data"]
    dump(manifest, m)
    print(NAME, "exact safe process snapshots/metrics/plot deduplicated and safely re-bundled")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    replace(a.source, a.root)
