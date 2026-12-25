"""Archive exact original mathematical Allen-Cahn numerical contract audit."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_abstract_allen_cahn_contract_data"
SOURCE = "bbbddd492ded06ca63961a5bb9e25565ebdc38d4"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3995"
RAW = "3ccb8f1236db44e0b0105e88fd52b589f91ae85dc1b107769c675445824fba29"


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def energy(u, eps, periodic):
    n = u.shape[-1] - (not periodic)
    dx = 2 / n
    jump = np.roll(u, -1, axis=-1) - u if periodic else np.diff(u, axis=-1)
    potential = 1.25 * (1 - u * u) ** 2
    pot = dx * (
        potential.sum(axis=-1)
        if periodic
        else potential[:, 1:-1].sum(axis=-1) + 0.5 * (potential[:, 0] + potential[:, -1])
    )
    return 0.5 * eps * eps / dx * (jump * jump).sum(axis=-1) + pot


def stage(compact, native, catalog, out):
    c = json.loads(catalog.read_text())
    s = read_zip(compact)
    r = json.loads(s["report.json"])
    assert sha(native.read_bytes()) == RAW == c["native_archive"]["sha256"]
    evidence = {}
    orig = {}
    with zipfile.ZipFile(native) as z:
        for q in c["files"]:
            n = q["name"]
            b = z.read(n)
            assert sha(b) == q["sha256"] and len(b) == q["bytes"]
            assert not any(t in b for t in BAD)
            evidence[n] = b
            orig[n] = sha(b)
        for name in ("report.json", "fields.png"):
            b = z.read("campaign/" + name)
            assert b == s[name]
            evidence[name] = b
    for m in r["cases"]:
        a = arrays(evidence["campaign/" + m["id"] + ".npz"])
        per = m["periodic"]
        eps = m["eps"]
        assert a["reference"].shape == (51, 512 + (not per))
        errors = [rel(a[f"fd{n}"], a["reference"][:, :: 512 // n]) for n in (64, 128, 256)]
        e = energy(a["fd256"], eps, per)
        np.testing.assert_allclose(e, a["energy"], rtol=1e-12, atol=1e-12)
        vals = {
            "errors": errors,
            "max_energy_growth": max(0, np.diff(e).max()),
            "energy_initial": e[0],
            "energy_final": e[-1],
            "overshoot": max(0, abs(a["fd256"]).max() - 1),
        }
        for k, v in vals.items():
            np.testing.assert_allclose(v, m[k], rtol=1e-10, atol=1e-12)
    a = arrays(evidence["campaign/legacy.npz"])
    legacy = {
        "time_alignment_error": rel(a["task_u"][:, 1:-1], a["task_independent"]),
        "dataset_error": rel(a["dataset_u"], a["dataset_independent"]),
        "cross_error": rel(a["cross_u"], a["cross_independent"]),
        "seam_error": abs(a["cross_u"][:, 0] + 1).max(),
    }
    assert r["status"] == "REJECT"
    for k, key in (
        ("time_alignment_error", "time_alignment_error"),
        ("dataset_error", "dataset_error"),
        ("cross_error", "crossframework_error"),
        ("seam_error", "crossframework_seam_mismatch"),
    ):
        np.testing.assert_allclose(legacy[k], r[key], rtol=1e-10, atol=1e-12)
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    rows = r["cases"]
    cols = {
        "configuration_id": np.arange(20),
        "epsilon": np.array([m["eps"] for m in rows]),
        "periodic": np.array([m["periodic"] for m in rows]),
        **{
            k: np.asarray([m[k] for m in rows])
            for k in ("errors", "max_energy_growth", "energy_initial", "energy_final", "overshoot")
        },
    }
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
            "schema": "pinneapple.abstract_allen_cahn_contract/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "native_archive_sha256": RAW,
            "original_member_hashes": orig,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REJECT",
            "geometry": "Actual mathematical 1D interval fields (periodic and Dirichlet separate endpoint counts), no CAD",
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
        "title": "Original dimensionless Allen-Cahn numerical protocol contract",
        "description": "Twenty actual distinct mathematical variants each with 3 FD and one spectral field integration (80 total). Original native fields and legacy protocol reference arrays, all actual endpoint counts retained separately. REJECT on fine-error decrease and protocol seam checks; no new learned model.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT, exact original field-grid comparison, Lyapunov energy, bounds and legacy reference differences replayed; no physical validation.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 20,
                "description": "Twenty original mathematical protocol variants, no training",
            }
        },
        "split_rule": "Deterministic mathematical numerical comparison only",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original mathematical protocol identity or dimensionless numerical metric",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": {
            f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size}
            for f in dest.iterdir()
        },
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: entry}})
    print(NAME, RAW, len(orig))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "catalog", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.catalog, a.out)
