"""Stage exact JAX-DIPS mathematical interface and JaxSSO civil beam numerical data."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from import_supplementary_contracts import BAD, arrays, dump, metadata, rel, sha


def read(p):
    with zipfile.ZipFile(p) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def dips(root, out):
    d = root / "dips"
    p = next(d.glob("*.zip"))
    c = json.loads((d / "dips_catalog.json").read_text())
    digest = sha(p.read_bytes())
    assert digest == c["archive"]["sha256"]
    original = read(p)
    report = original["actual/report.json"]
    assert sha(report) == c["report_sha256"]
    r = json.loads(report)
    assert r["verification"]["status"] == "REVIEW"
    assert r["commit"] == c["upstream"]["commit"]
    e = {}
    transformed = []
    omitted = []
    for k, b in original.items():
        if not k.startswith("actual/") or k.endswith("worker.log"):
            omitted.append(k)
            continue
        if any(x in b for x in BAD):
            assert k.endswith("runtime_freeze.txt") and not any(x in b for x in BAD[2:])
            raw = b
            b = re.sub(rb"/workspace/[^\s\"'<>;,]+", b"[RUNTIME_LOCATOR_REDACTED]", b)
            transformed.append({"name": k, "original_sha256": sha(raw), "public_sha256": sha(b)})
        e[k] = b
    for row in r["levels"]:
        n = row["n"]
        k = f"actual/interface_{n}.npz"
        assert sha(e[k]) == c["dataset"]["sha256"][f"interface_{n}.npz"]
        a = arrays(e[k])
        assert a["coordinates"].shape == (n**3, 3) and a["phi"].shape == (3, n**3)
        band = abs(a["exact_phi"]) < 2 * row["dx"]
        rms = np.sqrt(((a["phi"] - a["exact_phi"]) ** 2 * band).sum(axis=1) / band.sum(axis=1))
        np.testing.assert_allclose(rms, row["band_rms"], rtol=1e-12, atol=1e-15)
        area = a["cell_area"].sum(axis=1)
        vol = a["cell_volume"].sum(axis=1)
        # Native float32 summation order can differ by rounding when repacking strided arrays.
        np.testing.assert_allclose(area, row["area"], rtol=3e-6)
        np.testing.assert_allclose(vol, row["volume"], rtol=3e-6)
    cols = {k: np.asarray([row[k] for row in r["levels"]]) for k in r["levels"][0]}
    e["campaign/report.json"] = json.dumps(
        {
            "status": "REVIEW",
            "original_report_member": "actual/report.json",
            "original_report_sha256": sha(report),
            "scope": r["scope"],
        },
        indent=2,
    ).encode()
    e["original_archive_manifest.json"] = json.dumps(
        {
            "source_archive_sha256": digest,
            "original_members": {k: sha(v) for k, v in original.items()},
            "transformed": transformed,
            "omitted": omitted,
            "omissions": "Original project source pinned to PR; no bundled LGPL code, installation logs or bytecode; runtime location redaction disclosed.",
        },
        indent=2,
    ).encode()
    assert not any(x in b for x in BAD for b in e.values())
    card = {
        "source_commit": c["head_sha"],
        "files": [{"name": k, "sha256": sha(b), "bytes": len(b)} for k, b in original.items()],
    }
    name = "campaign_jax_dips_interface_reference_data"
    m = metadata(
        out,
        name,
        4011,
        card,
        e,
        digest,
        {"reference__" + k: v for k, v in cols.items()},
        {
            "reference": {
                "n": 3,
                "description": "Three actual numerical grid refinements; not training groups",
            }
        },
        "Native JAX-DIPS passive mathematical interface reference",
        "Actual dimensionless passive 3D interface advection and native geometric quadrature on 17³/25³/33³ grids, 3 frames per grid; not elliptic or Navier-Stokes solver and no learned model.",
        "Original REVIEW18/0/3 retained. Archived narrow-band and geometric sums replayed within numerical precision; no physical experiment or qualification.",
        extra={
            "backend_license": c["upstream"]["license"],
            "tags": ["experimental", "numerical-reference"],
            "split_rule": "Original numerical reference grids only",
        },
    )
    return name, m


def sso(root, out):
    d = root / "sso"
    p = next(d.glob("*.zip"))
    digest = sha(p.read_bytes())
    assert digest == "7d4038c49dde6efac44eac9f117a17c909fad73ce1fb487aa21991549a86d5e7"
    e = read(p)
    r = json.loads(e["metadata.json"])
    assert sha(e["fields.npz"]) == r["npz_sha256"]
    assert e["JaxSSO_civil_beams.png"] == next(d.glob("*.png")).read_bytes()
    a = arrays(e["fields.npz"])
    cols = {
        "case": [],
        "elements": [],
        "tip_displacement_m": [],
        "exact_tip_m": [],
        "displacement_relative_l2": [],
        "rotation_relative_l2": [],
    }
    for row in r["records"]:
        k = row["case"]
        u = a[k + "_displacement_rotation"]
        v = a[k + "_displacement_rotation_exact"]
        np.testing.assert_allclose(
            rel(u[:, :3], v[:, :3]), row["displacement_relative_l2"], rtol=1e-10, atol=1e-15
        )
        np.testing.assert_allclose(
            rel(u[:, 3:], v[:, 3:]), row["rotation_relative_l2"], rtol=1e-10, atol=1e-15
        )
        np.testing.assert_allclose(u[-1, 1], row["tip_displacement_m"], rtol=1e-12)
        assert len(a[k + "_beam_cells"]) == row["config"]["elements"]
        for name in cols:
            cols[name].append(row["config"]["elements"] if name == "elements" else row[name])
    for k, m in r["arrays"].items():
        assert list(a[k].shape) == m["shape"] and str(a[k].dtype) == m["dtype"]
    card = {
        "source_commit": r["source_commit"],
        "files": [{"name": k, "sha256": sha(v), "bytes": len(v)} for k, v in e.items()],
    }
    e["campaign/report.json"] = json.dumps(
        {
            "status": "NOT_RUN",
            "scope": "Native numerical comparison only; original source issued no VeriPhysics report",
            "metadata": r,
        },
        indent=2,
    ).encode()
    assert not any(x in b for x in BAD for b in e.values())
    name = "campaign_jaxsso_civil_beam_reference_data"
    m = metadata(
        out,
        name,
        4013,
        card,
        e,
        digest,
        {"reference__" + k: np.asarray(v) for k, v in cols.items()},
        {
            "reference": {
                "n": 3,
                "description": "Three original civil numerical configurations; no supervised split",
            }
        },
        "Native JaxSSO civil beam numerical reference",
        "Three independently reexecuted actual JaxSSO civil Euler–Bernoulli beam configurations on 2/4/8 element line meshes, native displacement, rotation and reactions vs analytical references. No neural model or experimental qualification.",
        "Original numerical comparisons reproduced; VeriPhysics NOT_RUN (no original report). No structural qualification.",
        extra={
            "backend_license": r["license"],
            "tags": ["experimental", "numerical-reference"],
            "split_rule": "Original distinct beam reference configurations only",
        },
    )
    for k, v in m["columns"].items():
        if k.endswith("_m"):
            v["unit"] = "m"
    return name, m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(
        a.out / "manifest.fragment.json",
        {"models": {}, "datasets": dict(fn(a.root, a.out) for fn in (dips, sso))},
    )
