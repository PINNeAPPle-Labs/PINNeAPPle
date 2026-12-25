"""Stage exact original educational civil numerical eigen reference without a learned model."""

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_square_bar_reference_data"
SOURCE = "11d3f36cbe5cbd2d2073bfdeb4c507a3e41b9bd7"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3989"
DATA = "14f1b727dd929ecb4d6cacfc6aa95609d7994bed9490c02280cca28eb0ce98b3"


def replay(d, c, m):
    X = d["points_m"]
    u = d["native_u_m"]
    rf = d["native_reaction_N"]
    ap = d["applied_N"]
    L, a, T = (c[k] for k in ("L", "a", "T"))
    E = c["E_Pa"]
    nu = c["nu"]
    root = np.isclose(X[:, 0], 0, atol=1e-12)
    assert d["connectivity"].shape == (m["elements"], 8)
    load = np.cross(X, ap).sum(0)
    torque = np.cross(X[root], rf[root]).sum(0)
    xx = np.unique(X[:, 0])
    angles = []
    for x in xx:
        ids = np.isclose(X[:, 0], x, rtol=0, atol=1e-12)
        yz = X[ids, 1:]
        du = u[ids, 1:]
        angles.append(np.sum(yz[:, 0] * du[:, 1] - yz[:, 1] * du[:, 0]) / np.sum(yz * yz))
    angles = np.array(angles)
    np.testing.assert_allclose(angles, d["twist_angle_rad"], rtol=1e-10, atol=1e-12)
    inside = (xx > 0.3 * L) & (xx < 0.7 * L)
    rate = np.polyfit(xx[inside], angles[inside], 1)[0]
    mid = np.isclose(X[:, 0], L / 2) & np.isclose(X[:, 1], a / 2) & np.isclose(X[:, 2], 0)
    assert np.count_nonzero(mid) == 1
    shear = abs(d["native_stress_Pa"][mid, 5]).mean()
    G = E / (2 * (1 + nu))
    rate_ref = T / (0.1406 * G * a**4)
    shear_ref = T / (0.208 * a**3)
    work = 0.5 * np.sum(d["builtin_u_m"] * ap)
    vals = {
        "twist_rate_rad_m": rate,
        "twist_reference_rad_m": rate_ref,
        "twist_error": abs(rate / rate_ref - 1),
        "shear_Pa": shear,
        "shear_reference_Pa": shear_ref,
        "shear_error": abs(shear / shear_ref - 1),
        "force_error": np.linalg.norm(rf[root].sum(0) + ap.sum(0)) / (T / a),
        "moment_error": np.linalg.norm(load + torque) / T,
        "applied_torque_error": np.linalg.norm(load - [T, 0, 0]) / T,
        "same_mesh_displacement_error": np.max(abs(d["builtin_u_m"] - u)) / np.max(abs(u)),
        "half_work_J": work,
        "energy_error": abs(m["strain_energy_J"] - work) / max(abs(work), 1e-30),
    }
    for k, v in vals.items():
        np.testing.assert_allclose(v, m[k], rtol=1e-8, atol=1e-12)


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
            replay(d, cfg, metric)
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
    for k in ("plan.json", "dataset.json", "study.json", "report.json", "square_bar.png"):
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
            "schema": "pinneapple.civil_square_bar_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Original 16 low-load educational square specimen meshes and 3 refinements, native and built-in FEM fields and original CCX decks/logs. No physical qualification.",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {
        "L": "m",
        "a": "m",
        "T": "N*m",
        "twist_rate_rad_m": "rad/m",
        "twist_reference_rad_m": "rad/m",
        "shear_Pa": "Pa",
        "shear_reference_Pa": "Pa",
        "strain_energy_J": "J",
        "half_work_J": "J",
    }
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original civil educational square-section numerical reference",
        "description": "16 original independent low-load teaching configurations and 3 mesh tiers; actual native CCX and built-in meshes/fields and original analytical comparator. No model or training.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; illustrative low-load numerical reference only, no physical qualification",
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
