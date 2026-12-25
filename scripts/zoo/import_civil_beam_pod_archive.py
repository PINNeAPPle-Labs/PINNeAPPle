"""Exact original numerical POD-Galerkin archive; non-neural model accessed as dataset artifact."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.sparse import coo_matrix

from pinneapple_simulation.numerical_solvers.solid_fem import SolidFEM, box_mesh

NAME = "campaign_civil_beam_pod_archive_data"
SOURCE = "b8cd1e32697156780673fdb3ea7ee1f04ae6495c"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3990"
DATA = "c17ac97de0c58d112e757d521b44afccfd2a67846ffd2ca025f9dcee22336fd3"
ROM = "7777cf3425b84b9e6faf75333b31f428752727b47b63f39fff77fde0a7ccc1f3"
MESH = "79217062225dd4fb512fa48bdfdad81cc40a646c18dcb541e2abee9aa6a46a14"


def stage(compact, raw, rom, mesh, out):
    s = read_zip(compact)
    d = arrays(s["dataset.npz"])
    a = arrays(s["rom.npz"])
    r = json.loads(s["report.json"])
    pred = arrays(s["predictions.npz"])
    assert s["dataset.npz"] == raw.read_bytes() and sha(s["dataset.npz"]) == DATA
    assert (
        s["rom.npz"] == rom.read_bytes()
        and sha(s["rom.npz"]) == ROM
        and sha(mesh.read_bytes()) == MESH
    )
    assert (
        r["decision"] == "REJECT"
        and a["basis"].shape == (2604, 4)
        and int(a["rank"]) == r["rank"] == 4
    )
    y = d["u"].reshape(20, -1)
    _, singular, vt = np.linalg.svd(y[:12], full_matrices=False)
    np.testing.assert_allclose(singular, a["singular_values"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(abs(vt[:4] @ a["basis"]), np.eye(4), atol=1e-9)
    np.testing.assert_array_equal(a["train_parameters"], d["params"][:12])
    scale = np.maximum(d["params"][:12].std(0), 1e-12)
    np.testing.assert_array_equal(a["train_scale"], scale)
    values = []
    metrics = []
    b = a["basis"]
    fixed = d["fixed"]
    free = np.setdiff1d(np.arange(2604), fixed)
    for i, (h, w, _angle) in enumerate(d["params"][12:], start=12):
        m = box_mesh(2.0, w, h, 30, 3, 6)
        np.testing.assert_array_equal(m.nodes, d["coords"][i])
        np.testing.assert_array_equal(m.elements, d["elements"])
        f = SolidFEM(m)
        ke, *_ = f._element_matrices()
        dof = (3 * m.elements[:, :, None] + np.arange(3)).reshape(len(m.elements), 24)
        k = coo_matrix(
            (ke.ravel(), (np.repeat(dof, 24, axis=1).ravel(), np.tile(dof, (1, 24)).ravel())),
            shape=(2604, 2604),
        ).tocsr()
        load = d["applied"][i]
        u = b @ np.linalg.solve(b.T @ (k @ b), b.T @ load)
        ref = 0.5 * y[i] @ k @ y[i]
        residual = k @ u - load
        work = 0.5 * load @ u
        energy = 0.5 * u @ k @ u
        values.append(u)
        metrics.append(
            {
                "free_residual": np.linalg.norm(residual[free]) / 10,
                "energy_relative_error": abs(energy - ref) / abs(ref),
                "energy_identity": abs(energy - work) / max(abs(work), 1e-30),
                "fixed_error": abs(u[fixed]).max(),
            }
        )
    p = np.stack(values)
    np.testing.assert_allclose(p[4:], pred["locked"], rtol=1e-7, atol=1e-12)
    base = y[
        [
            np.argmin(np.linalg.norm((d["params"][:12] - q) / scale, axis=1))
            for q in d["params"][16:]
        ]
    ]
    np.testing.assert_array_equal(base, pred["nearest"])
    np.testing.assert_array_equal(y[16:], pred["native"])

    def rel(p, t):
        return np.linalg.norm(p - t, axis=1) / np.linalg.norm(t, axis=1)

    np.testing.assert_allclose(rel(p[4:], y[16:]), r["locked_relative"], atol=1e-8)
    np.testing.assert_allclose(rel(base, y[16:]), r["nearest_relative"], rtol=1e-10)
    radius = np.quantile(abs(p[:4] - y[12:16]), 0.9)
    np.testing.assert_allclose(radius, r["dev_radius"], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(np.mean(abs(p[4:] - y[16:]) <= radius), r["coverage"], atol=1e-12)
    for key, v in r["locked_metrics"].items():
        np.testing.assert_allclose(max(m[key] for m in metrics[4:]), v, rtol=1e-6, atol=1e-9)
    evidence = {
        k: s[k] for k in ("dataset.npz", "rom.npz", "report.json", "predictions.npz", "rom.png")
    }
    with zipfile.ZipFile(mesh) as z:
        for n in z.namelist():
            if n.endswith("/"):
                continue
            evidence[n] = z.read(n)
        assert (
            evidence["independent_mesh/mesh_study.json"] == s["independent_mesh/mesh_study.json"]
            if "independent_mesh/mesh_study.json" in s
            else True
        )
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    normal = {}
    splits = {}
    for role, ids in r["groups"].items():
        cols = {
            "configuration_id": np.array(ids),
            "height_m": d["params"][ids, 0],
            "width_m": d["params"][ids, 1],
            "load_angle_deg": d["params"][ids, 2],
            "native_displacement_m": d["u"][ids],
            "force_moment_energy_analytic_errors": d["metrics"][ids],
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original independent numerical geometry groups",
        }
    np.savez_compressed(dest / "data.npz", **normal)
    (dest / "rom.npz").write_bytes(s["rom.npz"])
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in evidence.items():
            assert not any(t in v for t in BAD)
            z.writestr(k, v)
            members.append({"name": k, "size": len(v), "sha256": sha(v)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_beam_pod_archive/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA,
            "original_rom_sha256": ROM,
            "original_mesh_archive_sha256": MESH,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REJECT",
            "geometry": "Actual 20 original C3D8 numerical configurations, 868 nodes and 540 cells each, plus independent 3 mesh tiers",
            "trained_neural_model": False,
            "trained_rom": True,
            "publication_blockers": [],
        },
    )
    entry = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original civil parametric low-load POD-Galerkin archive",
        "description": "20 actual built-in 3D FEM groups and actual train-SVD rank-four non-neural Galerkin basis; no neural training or speedup promise. Original REJECT on full residual, energy and coverage.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT, exact original basis, held-out numerical comparison independently replayed; no physical qualification.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-academic", "rom"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original physically independent 12/4/4 groups",
        "columns": {
            k: {
                "unit": "m" if k.endswith("_m") else "deg" if k.endswith("_deg") else "1",
                "dtype": str(v.dtype),
                "description": "Original numerical group geometry, native field or reference metric",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "inference_artifact": "rom.npz",
        "production_approved": False,
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: entry}})
    print(NAME, "exact basis, all locked Galerkin metrics replayed", r["locked_metrics"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw", "rom", "mesh", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.rom, a.mesh, a.out)
