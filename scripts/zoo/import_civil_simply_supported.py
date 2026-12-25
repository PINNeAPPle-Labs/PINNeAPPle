"""Verify exact original low-load educational native and built-in static dataset."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_simply_supported_reference_data"
SOURCE = "0d4913dcadd8619fe396345159b19cc13aaae1cf"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3988"
RAW = "57cf197f69643f882dfe887062b954bc06c7d3751ec36b236fca291415e959fc"


def verify(a, m, c):
    x = a["coords"]
    u = a["native_displacement"]
    ap = a["applied"]
    reaction = np.where(a["fixed_mask"], a["native_reactions"], 0)
    P = abs(ap[:, 2].sum())
    L, W, H = np.ptp(x, axis=0)
    E = c["material_E"]
    nu = c["nu"]
    q = c["pressure_Pa"] * W
    left = np.isclose(x[:, 0], 0) & np.isclose(x[:, 2], -H / 2)
    right = np.isclose(x[:, 0], L) & np.isclose(x[:, 2], -H / 2)
    mid = np.isclose(x[:, 0], L / 2) & np.isclose(x[:, 2], 0)
    fiber = np.isclose(x[:, 0], L / 2) & np.isclose(x[:, 2], -H / 2)
    support = np.array([reaction[left, 2].sum(), reaction[right, 2].sum()])
    inertia = W * H**3 / 12
    G = E / (2 * (1 + nu))
    eb = 5 * q * L**4 / (384 * E * inertia)
    ref = eb + q * L**2 / (8 * (5 / 6) * G * W * H)
    d = -u[mid, 2].mean()
    s = abs(a["native_stress"][fiber, 0].mean())
    ref_s = q * L**2 / 8 * (H / 2) / inertia
    work = 0.5 * np.sum(ap * a["builtin_displacement"])
    vals = {
        "force_error": np.linalg.norm(reaction.sum(0) + ap.sum(0)) / P,
        "moment_error": np.linalg.norm(np.cross(x, reaction + ap).sum(0)) / (P * L),
        "left_right_reaction_N": support,
        "reaction_partition_error": np.max(abs(support / (P / 2) - 1)),
        "fixed_error": abs(u[a["fixed_mask"]]).max(),
        "mid_deflection_m": d,
        "deflection_reference_m": ref,
        "euler_bernoulli_deflection_m": eb,
        "deflection_error": abs(d / ref - 1),
        "mid_fibre_error": abs(s / ref_s - 1),
        "ccx_builtin_max_relative": abs(u - a["builtin_displacement"]).max() / abs(u).max(),
        "builtin_half_work_J": work,
        "builtin_energy_error": abs(m["builtin_energy_J"] - work) / abs(work),
        "builtin_force_error": np.linalg.norm((a["builtin_reactions"] + ap).sum(0)) / P,
        "builtin_moment_error": np.linalg.norm(np.cross(x, a["builtin_reactions"] + ap).sum(0))
        / (P * L),
    }
    for k, v in vals.items():
        np.testing.assert_allclose(v, m[k], rtol=1e-9, atol=1e-12)


def stage(compact, native, out):
    s = read_zip(compact)
    r = json.loads(s["report.json"])
    assert r["decision"] == "REVIEW" and sha(native.read_bytes()) == RAW
    evidence = {}
    orig = {}
    with zipfile.ZipFile(native) as z:
        for p, h in r["file_sha256"].items():
            b = z.read("campaign/" + p)
            assert sha(b) == h
        for i, m in enumerate(r["tiers"]):
            p = f"campaign/tier{i}/"
            a = arrays(z.read(p + "fields.npz"))
            c = json.loads(z.read(p + "settings.json"))
            assert a["elements"].shape == (m["elements"], 8)
            verify(a, m, c)
        for n in z.namelist():
            if n.endswith("/") or not z.getinfo(n).file_size:
                continue
            b = z.read(n)
            assert not any(t in b for t in BAD) and not b.startswith(b"\x7fELF")
            evidence[n] = b
            orig[n] = sha(b)
    evidence.update({k: s[k] for k in ("report.json", "beam.png")})
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": RAW,
                "original_member_hashes": orig,
                "omissions": "Only empty original files omitted; all original actual fields, decks and logs preserved.",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {k: np.asarray([m[k] for m in r["tiers"]]) for k in r["tiers"][0]}
    np.savez_compressed(dest / "data.npz", **{"reference__" + k: v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_simply_supported/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "native_archive_sha256": RAW,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REVIEW",
            "geometry": "Actual three educational structured native hexahedral meshes, 80/640/3840 cells, full native and built-in fields, boundary faces and supports. No physical CAD.",
            "publication_blockers": [],
        },
    )
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original low-load educational simply supported numerical comparison",
        "description": "Three original independent mesh tiers with actual native CCX and built-in FEM force, moment and stiffness-work checks. Lower 100 Pa only, original larger load not validated; nonmonotone analytic error preserved.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW, no experimental qualification; no model.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-academic"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {"n": 3, "description": "Three native mesh tier records, no training"}
        },
        "split_rule": "Numerical mesh reference only",
        "columns": {
            k: {
                "unit": "m"
                if k.endswith("_m")
                else "J"
                if k.endswith("_J")
                else "N"
                if k.endswith("_N")
                else "1",
                "dtype": str(v.dtype),
                "description": "Original numerical reference metric",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: m}})
    print(NAME, RAW, len(orig))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
