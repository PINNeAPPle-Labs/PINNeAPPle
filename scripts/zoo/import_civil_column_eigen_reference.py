"""Stage exact original educational civil numerical eigen reference without a learned model."""

import argparse
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_column_eigen_reference_data"
SOURCE = "9fa95706dbbf507713c78f008f0d0ced35ae293f"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3982"
DATA = "a6946cfb4fd8e1ac2d4654acb28731f16325a0c28e53399f4a93264bfb632fb2"


def replay(d, c, m, dat, frd):
    L, a = c["L_m"], c["a_m"]
    ref = np.pi**2 * c["E_Pa"] * a**4 / (48 * L**2)
    marker = "B U C K L I N G   F A C T O R   O U T P U T"
    assert marker in dat
    rows = re.findall(r"^\s*(\d+)\s+([+\-\d.Ee]+)\s*$", dat.split(marker)[-1], re.MULTILINE)
    assert [int(i) for i, _ in rows] == [1, 2]
    vals = np.array([float(v) for _, v in rows])
    headers = [float(s.split()[2]) for s in frd.splitlines() if s.strip().startswith("100CL")]
    assert len(headers) == 3 and headers[0] == 0
    np.testing.assert_allclose(headers[1:], vals, rtol=1e-5, atol=0)
    np.testing.assert_array_equal(vals, d["eigenvalues"])
    X = d["points_m"]
    modes = d["modes"]
    positions = np.unique(X[:, 0])
    np.testing.assert_array_equal(positions, d["axial_position_m"])
    profiles = np.asarray(
        [
            [mode[np.isclose(X[:, 0], x, atol=1e-12, rtol=0), 1:].mean(0) for x in positions]
            for mode in modes
        ]
    )
    ana = 1 - np.cos(np.pi * positions / (2 * L))
    np.testing.assert_array_equal(profiles, d["lateral_profiles"])
    np.testing.assert_array_equal(ana, d["shape_analytic"])
    fitted = np.asarray([ana[:, None] * (ana @ profile) / (ana @ ana) for profile in profiles])
    metrics = {
        "euler_reference": ref,
        "eigenvalue_relative_error": np.max(abs(vals / ref - 1)),
        "pair_split_relative": abs(vals[0] - vals[1]) / np.mean(vals),
        "shape_error": max(
            np.linalg.norm(q - f) / np.linalg.norm(q) for q, f in zip(profiles, fitted, strict=True)
        ),
        "mode_orthogonality": abs(
            np.vdot(profiles[0], profiles[1])
            / (np.linalg.norm(profiles[0]) * np.linalg.norm(profiles[1]))
        ),
        "base_mode_displacement": abs(modes[:, X[:, 0] < 1e-9]).max(),
    }
    assert d["reference_state"].shape == (len(X), 3) and modes.shape == (2, len(X), 3)
    for k, v in metrics.items():
        np.testing.assert_allclose(v, m[k], rtol=1e-10, atol=1e-12)
    return metrics


def stage(compact, native, out):
    src = read_zip(compact)
    rows = json.loads(src["dataset.json"])
    study = json.loads(src["study.json"])
    report = json.loads(src["report.json"])
    assert (
        sha(src["dataset.json"]) == DATA == report["dataset_sha256"]
        and report["status"] == "REVIEW"
        and report["model"] is None
    )
    assert len(rows) == 16 and len(study["levels"]) == 3
    evidence = {}
    orig = {}
    with zipfile.ZipFile(native) as z:
        assert z.read("campaign/dataset.json") == src["dataset.json"]
        for k, m in [(f"case_{i:02}", r) for i, r in enumerate(rows)] + [
            (f"mesh_{i}", r) for i, r in enumerate(study["levels"])
        ]:
            b = f"campaign/{k}/"
            d = arrays(z.read(b + "fields.npz"))
            cfg = json.loads(z.read(b + "config.json"))
            metric = json.loads(z.read(b + "metrics.json"))
            assert all(metric[key] == m[key] for key in metric)
            replay(d, cfg, metric, z.read(b + "job.dat").decode(), z.read(b + "job.frd").decode())
        for n in z.namelist():
            p = PurePosixPath(n)
            if n.endswith("/") or p.parts[0] != "campaign" or len(p.parts) < 3:
                continue
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("unsafe original path")
            b = z.read(n)
            if not b:
                continue
            assert not any(t in b for t in BAD) and not b.startswith(b"\x7fELF")
            orig[n] = sha(b)
            evidence[n] = b
    for k in ("plan.json", "dataset.json", "study.json", "report.json", "eigen.png"):
        evidence[k] = src[k]
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": orig,
                "omissions": "empty files and redundant source run.py already pinned",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        "configuration_id": np.arange(16),
        **{k: np.asarray([v[k] for v in rows]) for k in rows[0]},
    }
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_column_eigen_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Original 16 numerical educational specimen meshes plus 3 refinements, actual eigenvectors and separate zero reference state, DAT/FRD/CCX decks. No physical qualification.",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {"L_m": "m", "a_m": "m", "mode_factors": "1", "euler_reference": "N"}
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original civil educational column numerical eigen reference",
        "description": "16 actual original independent numerical configurations and 3 mesh tiers; native modes, separate zero reference state, actual original mesh/fields and analytical comparator. No model or training.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; numerical reference only, no physical strength or post-critical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-academic"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 16,
                "description": "All original independent numerical configurations, no model fitting",
            }
        },
        "split_rule": "Deterministic numerical reference only",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original numerical measurement or configuration",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": spec,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: m}})
    print(NAME, DATA, len(orig))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
