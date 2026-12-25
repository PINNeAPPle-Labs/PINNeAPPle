"""Stage exact native low-load civilian schematic shelf dataset, without a new model."""

import argparse
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

NAME = "campaign_civil_fillet_shelf_native_reference_data"
SOURCE = "6341880a07719e686295c6009c8efe1d9ae5f6b4"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3981"
REPORT = "ced0c88bb97e2b440c560b5688f65d30c4274305e32e3608d1567fc2e8ebb737"


def replay(d, m):
    X = d["coords"]
    u = d["displacement"]
    s = d["stress"]
    rf = d["reactions"]
    f = d["applied"]
    base = d["base"]
    top = d["top"]
    load = m["load_N"]
    b = 0.08
    w = 0.04
    t = 0.01
    zc = 0.4 * b
    reaction = rf[base].sum(0)
    moment = np.cross(X[base], rf[base]).sum(0) + np.cross(X[top], f[top]).sum(0)
    outer = (abs(X[:, 2] - zc) < 0.004) & (abs(X[:, 1] - w / 2) < 0.006) & (X[:, 0] < 1e-9)
    section = float(abs(s[outer, 2]).mean())
    ref = load * (b - zc) * (t / 2) / (w * t**3 / 12)
    vals = {
        "nodes": len(X),
        "elements": len(d["elements"]),
        "force_error": np.linalg.norm(reaction + [load, 0, 0]) / load,
        "moment_error": np.linalg.norm(moment) / (load * b),
        "fixed_error": abs(u[base]).max(),
        "mean_top_displacement_m": u[top, 0].mean(),
        "max_displacement_m": np.linalg.norm(u, axis=1).max(),
        "section_nodes": outer.sum(),
        "section_stress_Pa": section,
        "section_reference_Pa": ref,
        "section_relative_error": abs(section / ref - 1),
        "external_half_work_J": 0.5 * np.sum(f * u),
    }
    for k, v in vals.items():
        np.testing.assert_allclose(v, m[k], rtol=1e-10, atol=1e-12)
    return vals


def stage(compact, raw_a, raw_b, out):
    with zipfile.ZipFile(compact) as z:
        rb = z.read("campaign/report.json")
        plot = z.read("campaign/shelf.png")
    report = json.loads(rb)
    assert sha(rb) == REPORT and report["decision"] == "REVIEW"
    evidence = {"report.json": rb, "shelf.png": plot}
    original = {}
    redacted = {}
    native = {}
    for archive in (raw_a, raw_b):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                p = PurePosixPath(n)
                if n.endswith("/") or p.parts[0] != "campaign" or len(p.parts) < 3:
                    continue
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("unsafe original path")
                b = z.read(n)
                if n in original:
                    assert original[n] == sha(b)
                    continue
                original[n] = sha(b)
                if p.name == "fields.npz":
                    native[p.parts[1]] = arrays(b)
                    evidence[n] = b
                elif p.name in {
                    "part.geo",
                    "metrics.json",
                    "config.json",
                    "gmsh.log",
                    "ccx.log",
                    "job.sta",
                    "job.cvg",
                }:
                    if b"/workspace/" in b or b"/home/agent/" in b:
                        assert p.name.endswith(".log") or p.name == "config.json"
                        orig = sha(b)
                        if p.name == "config.json":
                            a = json.loads(b)
                            a["mesh_source"] = PurePosixPath(a["mesh_source"]).name
                            b = (json.dumps(a, indent=2, ensure_ascii=False) + "\n").encode()
                        else:
                            b = re.sub(
                                rb"/(?:workspace|home/agent)/[^\s\'\"]+",
                                lambda m: b"<redacted-path>/" + m.group(0).rsplit(b"/", 1)[-1],
                                b,
                            )
                        redacted[n] = {
                            "original_sha256": orig,
                            "distributed_sha256": sha(b),
                            "transformation": "private execution/mesh source path only; original fields unchanged",
                        }
                    assert not any(t in b for t in BAD)
                    evidence[n] = b
    for n, h in report["file_sha256"].items():
        assert original["campaign/" + n] == h
    ids = ("tier0", "tier1", "tier2", "linearity")
    rows = [*report["tiers"], report["half_load"]]
    for k, m in zip(ids, rows, strict=True):
        replay(native[k], m)
    a, b = native["tier0"], native["linearity"]
    for k in ("coords", "elements", "boundary_faces"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ("displacement", "stress", "strain"):
        np.testing.assert_allclose(
            np.linalg.norm(a[k] - 2 * b[k]) / np.linalg.norm(a[k]),
            report["linearity"][k],
            rtol=1e-10,
            atol=1e-12,
        )
    np.testing.assert_allclose(
        abs(rows[0]["external_half_work_J"] / (4 * rows[-1]["external_half_work_J"]) - 1),
        report["linearity"]["external_work"],
        rtol=1e-10,
        atol=1e-12,
    )
    for k, v in report["last_mesh_change"].items():
        np.testing.assert_allclose(abs(rows[2][k] / rows[1][k] - 1), v, rtol=1e-10, atol=1e-12)
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archives_sha256": [sha(raw_a.read_bytes()), sha(raw_b.read_bytes())],
                "original_member_hashes": original,
                "modified_members": redacted,
                "omissions": "Redundant original FRD and INP/deck and empty files retained in private original raw archives. All four exact original full fields.npz, geometry sources, native coordinates/connectivity and numerical metrics retained publicly; no solver binaries.",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    # Four actual native cases as summary table; full exact native array files are evidence members, not table rows.
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    cols = {"case_index": np.arange(4), **{k: np.asarray([r[k] for r in rows]) for k in keys}}
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in evidence.items():
            assert not any(t in v for t in BAD)
            z.writestr(k, v)
            members.append({"name": k, "sha256": sha(v), "size": len(v)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_fillet_shelf_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_report_sha256": REPORT,
            "source_archive_sha256": sha(compact.read_bytes()),
            "source_native_archives_sha256": [sha(raw_a.read_bytes()), sha(raw_b.read_bytes())],
            "members": members,
            "geometry": "Original schematic L-shelf Gmsh .geo and all 4 native exact C3D10 numerical mesh/field arrays; low-load only, no original higher-load or physical approval",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    specs = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {
        "mesh_size": "m",
        "load_N": "N",
        "mean_top_displacement_m": "m",
        "max_displacement_m": "m",
        "section_stress_Pa": "Pa",
        "section_reference_Pa": "Pa",
        "external_half_work_J": "J",
    }
    spec = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original low-load civilian schematic filleted shelf native elastic reference",
        "description": "Three actual original mesh refinements at 50 N plus same-geometry 25 N native linearity check; all four exact native mesh and full displacement/stress/strain/reaction/applied field arrays accessible via evidence. No new pretrained model.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; all 24 numeric checks pass; no original 2kN or experimental qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-elastic"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 4,
                "description": "Original three mesh refinements and half-load check; full fields via evidence member",
            }
        },
        "split_rule": "Native numerical reference only, no model training",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original native numerical summary",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: spec}})
    print(NAME, REPORT, len(original), len(redacted))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw_a", "raw_b", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw_a, a.raw_b, a.out)
