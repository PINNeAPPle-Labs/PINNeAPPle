"""Stage exact original educational civil numerical eigen reference without a learned model."""

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_paired_beam_reference_data"
SOURCE = "75318dbf460666e3d8df8bb570b418f67a11a06f"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3987"
DATA = "cfd48da412127163b213c547f846bb142bbda9890c09e2ca3768e447f916abe9"


def replay(d, cfg, metric, mode):
    X = d["points_m"]
    root = np.isclose(X[:, 0], 0, atol=1e-12)
    L, W, H = (cfg[k] for k in ("L", "W", "H"))
    E = cfg["E_Pa"]
    nu = cfg["nu"]
    assert d["connectivity"].shape == (metric["elements"], 8) and len(X) == metric["nodes"]
    if mode == "static":
        P = cfg["P"]
        u = d["native_u_m"]
        stress = d["native_stress_Pa"]
        rf = d["native_reaction_N"]
        applied = d["applied_N"]
        assert u.shape == rf.shape == applied.shape == X.shape
        tip = np.isclose(X[:, 0], L, atol=1e-12)
        fiber = np.isclose(X[:, 0], L / 4, atol=1e-12) & np.isclose(X[:, 2], H / 2, atol=1e-12)
        Iy = W * H**3 / 12
        G = E / (2 * (1 + nu))
        d_ref = P * L**3 / (3 * E * Iy) + P * L / (5 / 6 * G * W * H)
        d_meas = -u[tip, 2].mean()
        s_ref = P * (L - L / 4) * (H / 2) / Iy
        work = 0.5 * float(np.sum(applied * d["builtin_u_m"]))
        vals = {
            "deflection_m": d_meas,
            "deflection_reference_m": d_ref,
            "deflection_error": abs(d_meas / d_ref - 1),
            "stress_error": abs(abs(stress[fiber, 0].mean()) / s_ref - 1),
            "force_error": np.linalg.norm(rf[root].sum(0) + applied.sum(0)) / P,
            "moment_error": np.linalg.norm(
                np.cross(X[root], rf[root]).sum(0) + np.cross(X, applied).sum(0)
            )
            / (P * L),
            "same_mesh_displacement_error": np.max(abs(u - d["builtin_u_m"])) / np.max(abs(u)),
            "half_work_J": work,
            "energy_error": abs(metric["strain_energy_J"] - work) / max(abs(work), 1e-30),
        }
    else:
        modes = d["native_modes"]
        freq = d["frequencies_Hz"]
        assert modes.shape == (4, len(X), 3)
        beta = 1.87510406871196
        A = W * H
        rho = cfg["rho"]
        ref = np.array(
            [
                beta**2 / (2 * np.pi * L**2) * np.sqrt(E * inertia / (rho * A))
                for inertia in (H * W**3 / 12, W * H**3 / 12)
            ]
        )
        xx = np.unique(X[:, 0])
        t = beta * xx / L
        sigma = (np.cosh(beta) + np.cos(beta)) / (np.sinh(beta) + np.sin(beta))
        shape = np.cosh(t) - np.cos(t) - sigma * (np.sinh(t) - np.sin(t))
        profiles = np.array(
            [
                [m[np.isclose(X[:, 0], v, rtol=0, atol=1e-12), 1:].mean(0) for v in xx]
                for m in modes[:2]
            ]
        )
        np.testing.assert_array_equal(profiles, d["first_two_profiles"])
        fit = np.array([shape[:, None] * (shape @ q) / (shape @ shape) for q in profiles])
        vals = {
            "frequencies_Hz": freq,
            "first_two_reference_Hz": ref,
            "frequency_error": np.max(abs(freq[:2] / ref - 1)),
            "shape_error": max(
                np.linalg.norm(q - f) / np.linalg.norm(q)
                for q, f in zip(profiles, fit, strict=True)
            ),
            "base_mode_displacement": abs(modes[:, root]).max(),
        }
    for k, v in vals.items():
        np.testing.assert_allclose(v, metric[k], rtol=1e-9, atol=1e-12)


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
            for mode in ("static", "modal"):
                p = f"campaign/{k}_{mode}/"
                d = arrays(z.read(p + "fields.npz"))
                cfg = json.loads(z.read(p + "config.json"))
                metric = json.loads(z.read(p + "metrics.json"))
                assert metric == m[mode]
                replay(d, cfg, metric, mode)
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
    for k in ("plan.json", "dataset.json", "study.json", "report.json", "paired_beams.png"):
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
        **{k: np.asarray([r["params"][k] for r in rows]) for k in rows[0]["params"]},
    }
    for mode in ("static", "modal"):
        cols.update({f"{mode}_{k}": np.asarray([r[mode][k] for r in rows]) for k in rows[0][mode]})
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
            "schema": "pinneapple.civil_paired_beam_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Original 16 paired independent educational geometries plus 3 mesh tiers, actual native static displacement/stress/reactions and distinct unloaded modal fields, built-in static FEM arrays, native CCX decks and logs. No physical qualification.",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {
        "L": "m",
        "W": "m",
        "H": "m",
        "P": "N",
        "static_deflection_m": "m",
        "static_deflection_reference_m": "m",
        "static_strain_energy_J": "J",
        "static_half_work_J": "J",
        "modal_frequencies_Hz": "Hz",
        "modal_first_two_reference_Hz": "Hz",
    }
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original civil educational paired static/modal beam reference",
        "description": "16 original paired distinct static/modal independent geometries and 3 mesh tiers; actual native CCX and built-in static outputs, original native modes and analytical comparison. No model or training.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; numerical low-load educational reference only, no physical qualification",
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
