"""Stage the exact original JAX-MD and JAX-SPH numerical references, no learned model."""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import h5py
import numpy as np
from import_supplementary_contracts import BAD, arrays, dump, metadata, sha


def stage(root, out, kind):
    c0 = json.loads((root / "mdsph/jax_particle_catalog.json").read_text())
    c = next(x for x in c0["references"] if x["name"] == kind)
    p = next((root / kind).glob("*.zip"))
    digest = sha(p.read_bytes())
    assert digest == c["archive"]["sha256"]
    with zipfile.ZipFile(p) as z:
        original = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    prefix = kind + "_final/"
    report = original[prefix + "report.json"]
    assert sha(report) == c["report_sha256"]
    r = json.loads(report)
    assert r["verification"]["status"] == c["status"] == "REVIEW"
    for n, d in c["npz_sha256"].items():
        assert sha(original[prefix + n]) == d
    evidence = {}
    transformations = []
    omitted = []
    for n, b in original.items():
        if not n.startswith(prefix) or n.endswith("worker.log"):
            omitted.append(n)
            continue
        if any(marker in b for marker in BAD):
            assert n.endswith(("run.log", "config.yaml", "runtime_freeze.txt"))
            # Only known runtime location is removed, preserving original digest.
            assert all(marker not in b for marker in BAD[2:])
            raw = b
            b = re.sub(rb"/workspace/[^\s\"'<>;,]+", b"[RUNTIME_LOCATOR_REDACTED]", b)
            transformations.append(
                {"name": n, "original_sha256": sha(raw), "public_sha256": sha(b)}
            )
        evidence[n] = b
    assert not any(marker in b for b in evidence.values() for marker in BAD)
    if kind == "md":
        for row in r["levels"]:
            a = arrays(evidence[prefix + f"md_{row['steps']}.npz"])
            p, v, f, en = a["coordinates"], a["velocity"], a["force"], a["energy"]
            ext = p[:, 1, 0] - p[:, 0, 0] - 1
            force = np.zeros_like(f)
            force[:, 0, 0] = 2 * ext
            force[:, 1, 0] = -2 * ext
            vals = {
                "max_position_error": abs(p - a["exact_coordinates"]).max(),
                "max_force_error": abs(f - force).max(),
                "energy_relative_drift": abs(en - en[0]).max() / en[0],
                "max_momentum": np.linalg.norm(v.sum(axis=1), axis=1).max(),
                "max_center_of_mass": np.linalg.norm(p.mean(axis=1), axis=1).max(),
            }
            for k, val in vals.items():
                np.testing.assert_allclose(val, row[k], rtol=1e-12, atol=1e-15)
        title = "Native JAX-MD inert mathematical spring pair"
        desc = "Actual native dimensionless NVE spring-pair trajectories at 100/200/400 increments with exact reference coordinates, energy, force, momentum and convergence checks. REVIEW, no learned model or material/physical qualification."
    else:
        for row in r["levels"]:
            n = row["n"]
            a = arrays(evidence[prefix + f"sph_{n}/fields.npz"])
            files = sorted(
                k for k in evidence if k.startswith(prefix + f"sph_{n}/") and k.endswith(".h5")
            )
            assert len(files) == 5
            for i, k in enumerate(files):
                with h5py.File(io.BytesIO(evidence[k]), "r") as h:
                    for source, target in (
                        ("r", "coordinates"),
                        ("u", "velocity"),
                        ("rho", "density"),
                        ("p", "pressure"),
                        ("mass", "mass"),
                    ):
                        np.testing.assert_array_equal(h[source][:], a[target][i])
                    assert np.all(h["tag"][:] == 0)
                assert a["time"][i] == (int(Path(k).stem.split("_")[-1]) + 1) * row["dt"]
            err = np.linalg.norm(a["velocity"] - a["exact_velocity"], axis=(1, 2)) / np.linalg.norm(
                a["exact_velocity"], axis=(1, 2)
            )
            np.testing.assert_allclose(err, row["relative_velocity_l2"], rtol=1e-12)
            np.testing.assert_allclose(a["kinetic_energy"], row["kinetic_energy"], rtol=1e-12)
            np.testing.assert_allclose(
                np.linalg.norm(a["momentum"], axis=1).max(),
                row["maximum_momentum_norm"],
                rtol=1e-12,
                atol=1e-15,
            )
        title = "Native JAX-SPH periodic mathematical reference"
        desc = "Actual weakly compressible periodic dimensionless Taylor–Green numerical reference, 100/400/1600 particles, five actual snapshots each. Native HDF5 and NPZ exact, nonmonotonic velocity error retained. REVIEW, no experimental or industrial qualification or model training."
    cols = {
        k: np.asarray([row[k] for row in r["levels"]])
        for k in r["levels"][0]
        if isinstance(r["levels"][0][k], (int, float, list))
    }
    normal = {"reference__" + k: v for k, v in cols.items()}
    evidence["campaign/report.json"] = json.dumps(
        {
            "status": "REVIEW",
            "original_report_member": prefix + "report.json",
            "original_report_sha256": sha(report),
            "scope": r["scope"],
        },
        indent=2,
    ).encode()
    evidence["original_archive_manifest.json"] = json.dumps(
        {
            "source_archive_sha256": digest,
            "original_members": {k: sha(v) for k, v in original.items()},
            "transformed": transformations,
            "omitted": omitted,
            "omissions": "Original project source pinned in PR, restore/CLI logs, empty logs and bytecode not redistributed. Native HDF5 and numeric outputs unchanged; runtime location redactions disclosed.",
        },
        indent=2,
    ).encode()
    catalog = {
        "source_commit": c0["head_sha"],
        "files": [
            {"name": n, "sha256": sha(original[n]), "bytes": len(original[n])} for n in original
        ],
    }
    name = f"campaign_jax_{kind}_native_reference_data"
    m = metadata(
        out,
        name,
        4008,
        catalog,
        evidence,
        digest,
        normal,
        {
            "reference": {
                "n": 3,
                "description": "Numeric refinement levels, not independent train/test cases",
            }
        },
        title,
        desc,
        "Original REVIEW; archived numeric checks reproduced, no training or physical approval.",
        extra={
            "backend_license": c["license"],
            "tags": ["experimental", "numerical-reference"],
            "split_rule": "Original numerical refinement levels only; no trained model",
        },
    )
    return name, m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(
        a.out / "manifest.fragment.json",
        {"models": {}, "datasets": dict(stage(a.root, a.out, k) for k in ("md", "sph"))},
    )
