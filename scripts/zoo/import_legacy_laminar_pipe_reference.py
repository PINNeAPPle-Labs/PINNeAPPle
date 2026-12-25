"""Stage exact original serial laminar pipe native reference without a new surrogate."""

import argparse
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

NAME = "campaign_civil_legacy_laminar_pipe_reference_data"
SOURCE = "6e4ee97fab7d2e71c8b5c6df9da7d045b9559ffd"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3979"
REPORT = "1e4e424b6c8fcfe8158bb4ed55fb26ed799a337b28987f3a85e8c879ce3aa7dc"


def labels(data):
    m = re.search(rb"\n\s*(\d+)\s*\(([^()]*)\)", data, re.DOTALL)
    if m is None:
        raise ValueError("original OpenFOAM label list missing")
    v = np.fromstring(m[2].decode(), dtype=np.int64, sep=" ")
    assert len(v) == int(m[1])
    return v


def replay(d, metric, settings, owner, neighbour, boundary):
    D, U, nu = settings["D"], settings["U"], settings["nu"]
    s, rad, u, v, p, phi = d["s"], d["radius"], d["axial"], d["volumes"], d["p"], d["phi"]
    exact = 2 * U * (1 - (rad / (D / 2)) ** 2)
    np.testing.assert_array_equal(exact, d["exact_axial"])
    compare = (s > 3 * D) & (s < 17 * D)
    l2 = np.sqrt(
        np.sum(v[compare] * (u[compare] - exact[compare]) ** 2)
        / np.sum(v[compare] * exact[compare] ** 2)
    )
    grad = -np.polyfit(s[compare], p[compare], 1, w=np.sqrt(v[compare]))[0]
    q = {}
    for m in re.finditer(rb"(inlet|outlet|wall)\s*\{([^}]+)\}", boundary):
        count = int(re.search(rb"nFaces\s+(\d+)", m[2])[1])
        start = int(re.search(rb"startFace\s+(\d+)", m[2])[1])
        q[m[1].decode()] = float(phi[start : start + count].sum())
    assert set(q) == {"inlet", "outlet", "wall"} and len(owner) == len(phi)
    sums = np.zeros(len(s))
    np.add.at(sums, owner, phi)
    np.add.at(sums, neighbour, -phi[: len(neighbour)])
    flow = abs(q["inlet"])
    ref = 32 * nu * U / D**2
    measured = {
        "velocity_relative_l2": l2,
        "gradient": grad,
        "gradient_reference": ref,
        "gradient_relative_error": abs(grad / ref - 1),
        "flow_m3_s": flow,
        "flow_relative_error": abs(flow / (np.pi * (D / 2) ** 2 * U) - 1),
        "global_flux_error": abs(sum(q.values())) / flow,
        "local_flux_error": np.max(abs(sums)) / flow,
    }
    for k, w in measured.items():
        np.testing.assert_allclose(w, metric[k], rtol=1e-9, atol=1e-12)
    return measured


def stage(compact, native, out):
    with zipfile.ZipFile(compact) as z:
        report_b = z.read("campaign/report.json")
        plot = z.read("campaign/pipe.png")
    report = json.loads(report_b)
    assert (
        sha(report_b) == REPORT
        and report["decision"] == "REVIEW"
        and report["original_default_analytic_screens_pass"]
    )
    evidence = {"report.json": report_b, "pipe.png": plot}
    original = {}
    redacted = {}
    cols_list = []
    with zipfile.ZipFile(native) as z:
        for name, digest in report["file_sha256"].items():
            assert sha(z.read("campaign/" + name)) == digest
        for i, metric in enumerate(report["tiers"]):
            base = f"campaign/tier{i}/"
            d = arrays(z.read(base + "fields.npz"))
            settings = json.loads(z.read(base + "settings.json"))
            assert len(d["centers"]) == [4800, 17100, 38400][i] and metric == json.loads(
                z.read(base + "metrics.json")
            )
            replay(
                d,
                metric,
                settings,
                labels(z.read(base + "constant/polyMesh/owner")),
                labels(z.read(base + "constant/polyMesh/neighbour")),
                z.read(base + "constant/polyMesh/boundary"),
            )
            n = len(d["centers"])
            cols_list.append(
                {
                    "tier": np.full(n, i),
                    "cell_index": np.arange(n),
                    "centers_m": d["centers"],
                    "volume_m3": d["volumes"],
                    "velocity_m_s": d["U"],
                    "kinematic_pressure": d["p"],
                    "axial_coordinate_m": d["s"],
                    "radius_m": d["radius"],
                    "axial_velocity_m_s": d["axial"],
                    "analytic_axial_velocity_m_s": d["exact_axial"],
                }
            )
        for n in z.namelist():
            p = PurePosixPath(n)
            if n.endswith("/") or p.parts[0] != "campaign" or len(p.parts) < 3:
                continue
            if ".." in p.parts or p.is_absolute():
                raise ValueError("unsafe archive path")
            b = z.read(n)
            if not b:
                continue
            if b.startswith(b"\x7fELF") or b.startswith(b"MZ"):
                raise ValueError("unexpected solver binary")
            original[n] = sha(b)
            if b"/workspace/" in b:
                assert p.name.startswith("log.")
                b = re.sub(
                    rb"/workspace/[^\s\"]+",
                    lambda m: b"<redacted-path>/" + m.group(0).rsplit(b"/", 1)[-1],
                    b,
                )
                redacted[n] = {
                    "original_sha256": original[n],
                    "distributed_sha256": sha(b),
                    "transformation": "private directory path only, basename preserved",
                }
            assert not any(t in b for t in BAD)
            evidence[n] = b
    evidence["native_redaction_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": original,
                "modified_members": redacted,
                "description": "Original report file_sha256 verified; unchanged native fields and mesh; private paths redacted only; runtime not included",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {k: np.concatenate([d[k] for d in cols_list]) for k in cols_list[0]}
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.legacy_laminar_pdf_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_report_sha256": REPORT,
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Original circular pipe native 3 mesh tiers and actual velocity/pressure/face flux, no CAD",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    specs = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {
        "centers_m": "m",
        "volume_m3": "m^3",
        "velocity_m_s": "m/s",
        "kinematic_pressure": "m^2/s^2",
        "axial_coordinate_m": "m",
        "radius_m": "m",
        "axial_velocity_m_s": "m/s",
        "analytic_axial_velocity_m_s": "m/s",
    }
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original fixed Re500 civil laminar pipe three-mesh native reference",
        "description": "60,300 actual cell fields in three original spatial meshes, exact default preserved. Original coarse/medium numerical gate failures retained, fine screens pass. Native U/p/phi and mesh files external evidence. No learned model.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW: numerical comparison only, no physical qualification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-fluid"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 60300,
                "description": "All actual numerical cells of three independent mesh refinements, no model training",
            }
        },
        "split_rule": "Deterministic reference mesh levels only",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original native CFD field, analytical comparison or numerical grid ID",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": specs,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: m}})
    print(NAME, len(cols["tier"]), len(redacted), len(original), REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
