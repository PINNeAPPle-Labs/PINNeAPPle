"""Archive exact training and evaluation windows of original low-Re educational ROM."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_wake_rom_archive_data"
SOURCE = "3b8cc4d7870e2d3087e642c84fdf11b58bf9a2cc"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3991"
ROM = "a1e0979bfe88477bd0c45290511f19447ea846ca97149e23a27d427a91e04479"
PLAN = "55b95113b36371d6dc4f2acf1f37251bcb231f3fc3a564d27deebf8f8c478710"
SOURCES = [
    "5048de2aba9ebab619abaa0a9713389f59fb2465597e5210400e2db4b1395c4f",
    "645f10b371fda9536639f7a2352191a7f3cdc76f3f6cf2dc752f5cf0fffa21c3",
    "3e9e1ccde93ebbd3bf5b45e09ba7ff1ebfa2c1dc091bf76dc85e2da87bc08d5c",
    "05957cc6bbd04aa29cb5af8f9c2cdc2eec57afd00c65486b6447efae9aec7193",
]


def flatten(d):
    fluid = ~d["mask"]
    return np.concatenate(
        [(d["rho"][:, fluid] - 1) / 0.1, d["ux"][:, fluid] / 0.1, d["uy"][:, fluid] / 0.1], axis=1
    )


def stage(compact, pilots, cases0, cases5, pred, out):
    s = read_zip(compact)
    r = json.loads(s["report.json"])
    a = arrays(s["rom.npz"])
    assert r["status"] == "REJECT" and r["selected_rank"] == 16 and a["basis"].shape == (25596, 16)
    assert (
        sha(s["rom.npz"]) == ROM == r["model_sha256"]
        and sha(s["plan.json"]) == PLAN == r["plan_sha256"]
    )
    assert [sha(p.read_bytes()) for p in (pilots, cases0, cases5, pred)] == SOURCES
    ev = {k: s[k] for k in ("plan.json", "report.json", "study.json", "rom.npz", "wake_rom.png")}
    orig = {}
    derived = {}
    meta = []
    groups = {}
    expected = {
        f"campaign/case_{i:02}/snapshots.npz": v for i, v in enumerate(r["snapshot_sha256"])
    }
    for f in (pilots, cases0, cases5):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.endswith("/") or n == "run.py":
                    continue
                b = z.read(n)
                assert not any(t in b for t in BAD)
                if n in orig:
                    assert orig[n] == sha(b)
                    continue
                orig[n] = sha(b)
                if not n.endswith("snapshots.npz"):
                    ev[n] = b
                    continue
                d = arrays(b)
                key = n.split("/")[1]
                assert len(d["step"]) == 100
                if key.startswith("case_"):
                    i = int(key.split("_")[-1])
                    assert orig[n] == expected[n] and np.array_equal(d["mask"], a["mask"])
                    assert all(np.isfinite(d[k]).all() for k in ("rho", "ux", "uy"))
                    ids = np.arange(40, 100) if i < 6 else np.arange(70, 83)
                    groups[i] = flatten(d)[ids]
                    meta.append((i, d["step"][ids], d["mask"].sum()))
                else:
                    ids = np.array([0, 39, 40, 70, 82, 99])
                    if key == "pilot_10":
                        assert not np.isfinite(d["rho"]).all()
                # Every retained sample is byte-exact array data from the original.
                keep = {
                    k: (v[ids] if k in ("rho", "ux", "uy", "step") else v) for k, v in d.items()
                }
                keep["original_frame_index"] = ids
                buf = io.BytesIO()
                np.savez_compressed(buf, **keep)
                b2 = buf.getvalue()
                path = n.replace("snapshots.npz", "selected_snapshots.npz")
                ev[path] = b2
                derived[path] = {
                    "source": n,
                    "original_sha256": orig[n],
                    "distributed_sha256": sha(b2),
                    "retained_frames": ids.tolist(),
                    "omitted_frames": list(sorted(set(range(100)) - set(ids.tolist()))),
                }
    train = np.stack([groups[i] for i in range(6)])
    mean = train.reshape(-1, 25596).mean(0, dtype=np.float64)
    np.testing.assert_array_equal(mean, a["mean"])
    basis = a["basis"]
    np.testing.assert_allclose(basis.T @ basis, np.eye(16), atol=1e-10)
    z = (train - mean) @ basis
    L = z[:, :-1].reshape(-1, 16)
    R = z[:, 1:].reshape(-1, 16)
    L = np.column_stack([L, np.ones(len(L))])
    reg = np.eye(17) * 1e-5
    reg[-1, -1] = 0
    theta = np.linalg.solve(L.T @ L + reg, L.T @ R)
    np.testing.assert_allclose(theta[:-1], a["A"], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(theta[-1], a["b"], rtol=1e-10, atol=1e-11)
    with zipfile.ZipFile(pred) as q:
        b = q.read("campaign/locked_predictions.npz")
        ev["locked_predictions.npz"] = b
        orig["campaign/locked_predictions.npz"] = sha(b)
        p = arrays(b)
    dev = []
    for i in range(6, 10):
        true = groups[i]
        latent = (true[0] - mean) @ basis
        seq = [latent.copy()]
        for _ in range(12):
            latent = latent @ a["A"] + a["b"]
            seq.append(latent.copy())
        calc = np.asarray(seq) @ basis.T + mean
        den = max(np.linalg.norm(true[1:] - mean), 1e-12)
        error = np.linalg.norm(calc[1:] - true[1:]) / den
        baseline = np.linalg.norm(true[0] - true[1:]) / den
        if i < 8:
            dev.append(error)
        else:
            np.testing.assert_array_equal(true, p["true"][i - 8])
            np.testing.assert_allclose(calc, p["prediction"][i - 8], rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(
                error, r["metrics"][str(i)]["forecast_relative_fluctuation"], rtol=1e-10
            )
            np.testing.assert_allclose(baseline, r["metrics"][str(i)]["persistence"], rtol=1e-10)
    np.testing.assert_allclose(np.mean(dev), r["selected_dev_error"], rtol=1e-10)
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    plan = json.loads(s["plan.json"])
    normal = {}
    splits = {}
    for role, ids in r["split"].items():
        cols = {
            "configuration_id": np.asarray(ids),
            "Re": np.asarray([plan["cases"][i]["Re"] for i in ids]),
            "perturb_seed": np.asarray([plan["cases"][i]["perturb_seed"] for i in ids]),
            "retained_frame_count": np.asarray([len(groups[i]) for i in ids]),
            "original_frame_count": np.full(len(ids), 100),
        }
        normal.update({f"{role}__{k}": v for k, v in cols.items()})
        splits[role] = {
            "n": len(ids),
            "description": "Original independent numerical trajectories, exact used training/evaluation windows in evidence",
        }
    np.savez_compressed(dest / "data.npz", **normal)
    (dest / "rom.npz").write_bytes(s["rom.npz"])
    ev["native_derivative_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": SOURCES,
                "original_member_hashes": orig,
                "derived_members": derived,
                "omissions": "Full original 100-frame native snapshots retained privately; public selected arrays preserve every actual training frame and every dev/locked evaluation frame, representative pilot and mesh frames; all coordinates, masks, initial/final populations and original metadata retained. No fake aggregate original hash.",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    members = []
    # Evidence NPZs already compressed; avoid redundant recompression cost.
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in ev.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_wake_rom_archive/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_plan_sha256": PLAN,
            "original_rom_sha256": ROM,
            "original_snapshot_sha256": r["snapshot_sha256"],
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REJECT",
            "geometry": "Actual fixed 2D numerical lattice and mask; no CAD",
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
        "title": "Original educational low-Re numerical flow POD affine ROM archive",
        "description": "Ten actual independent D2Q9 trajectories, original exact training last 60 frames per six train groups and 13 evaluated dev/locked frames per remaining group, exact original ROM, predictions, coordinates/masks, representative pilot/mesh frames and original failure records. Full 100-frame originals retained privately, explicit original/derivative hashes.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT, exact original affine map from training-only snapshots and all locked/development metrics replayed. Approximate macro balance only, no exact population ledger or measured validation.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-academic", "rom"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": splits,
        "split_rule": "Original independent 6/2/2 trajectories, no times randomly split",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original numerical trajectory identity or provenance",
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
    print(
        NAME,
        "exact training mean/affine coefficients, both development and both locked metrics replayed",
        len(derived),
        dest.joinpath("evidence.zip").stat().st_size,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "pilots", "cases0", "cases5", "pred", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.pilots, a.cases0, a.cases5, a.pred, a.out)
