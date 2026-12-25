"""Archive original dimensionless mathematical Kovasznay reference data."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

NAME = "campaign_analytical_kovasznay_reference_data"
SOURCE = "eb3f15214e233126ddcde1ec81aa6eab20cb578c"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3993"
RAW = "b044200680240711bfc02be3afed3e74d34c962e8f20f7a4f3849e42bf9a08cc"
REPORT = "17d405c6dbaa60f0fb180d9f8f8f2db8c84a76edc24fa70cd435a27fdcefa23e"


def field(x, y, re):
    k = 2 * np.pi
    lam = -2 * k * k / (re + np.sqrt(re * re + 4 * k * k))
    a = np.exp(lam * x)
    return 1 - a * np.cos(k * y), lam / k * a * np.sin(k * y), (1 - a * a) / 2


def fd(x, y, u, v, p, re):
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    def d1(f, axis):
        return (
            (f[2:, 1:-1] - f[:-2, 1:-1]) / (2 * dx)
            if axis == 0
            else (f[1:-1, 2:] - f[1:-1, :-2]) / (2 * dy)
        )

    def lap(f):
        c = f[1:-1, 1:-1]
        return (f[2:, 1:-1] - 2 * c + f[:-2, 1:-1]) / dx**2 + (
            f[1:-1, 2:] - 2 * c + f[1:-1, :-2]
        ) / dy**2

    a, b = u[1:-1, 1:-1], v[1:-1, 1:-1]
    r = np.stack(
        [
            a * d1(u, 0) + b * d1(u, 1) + d1(p, 0) - lap(u) / re,
            a * d1(v, 0) + b * d1(v, 1) + d1(p, 1) - lap(v) / re,
            d1(u, 0) + d1(v, 1),
        ]
    )
    flux = np.trapz(u[-1] - u[0], y) + np.trapz(v[:, -1] - v[:, 0], x)
    return np.sqrt(np.mean(r * r)), abs(flux)


def stage(compact, catalog, out):
    c = json.loads(catalog.read_text())
    assert sha(compact.read_bytes()) == RAW == c["archive"]["sha256"]
    e = {}
    orig = {}
    rows = []
    allfields = []
    with zipfile.ZipFile(compact) as z:
        r = json.loads(z.read("complete/report.json"))
        assert sha(z.read("complete/report.json")) == REPORT
        for n in z.namelist():
            if n.endswith("/") or not n.startswith("complete/"):
                continue
            b = z.read(n)
            assert not any(t in b for t in BAD)
            e[n] = b
            orig[n] = sha(b)
        for re in range(20, 81, 4):
            name = f"complete/case_{re}.npz"
            assert orig[name] == c["dataset"]["dataset_sha256"][name]
            d = arrays(e[name])
            m = json.loads(e[name.replace(".npz", ".json")])
            x, y = d["x"], d["y"]
            X, Y = np.meshgrid(x, y, indexing="ij")
            u, v, p = field(X, Y, re)
            for k, a in zip(("u", "v", "p"), (u, v, p), strict=True):
                np.testing.assert_allclose(a, d[k], rtol=1e-12, atol=1e-12)
            assert int(d["Re"]) == re and np.isnan(d["boundary_target"][:, 2]).all()
            bb = field(d["boundary_x"][:, 0], d["boundary_x"][:, 1], re)
            np.testing.assert_allclose(
                np.column_stack(bb[:2]), d["boundary_target"][:, :2], rtol=1e-12, atol=1e-12
            )
            for q in m["fd_levels"]:
                n = q["n"]
                if n == 65:
                    v = fd(x, y, d["u"], d["v"], d["p"], re)
                else:
                    xx = np.linspace(x[0], x[-1], n)
                    yy = np.linspace(y[0], y[-1], n)
                    XX, YY = np.meshgrid(xx, yy, indexing="ij")
                    v = fd(xx, yy, *field(XX, YY, re), re)
                np.testing.assert_allclose(v, [q["fd_rms"], q["net_flux"]], rtol=1e-10, atol=1e-12)
            assert (
                max(
                    m[k]
                    for k in ("dataset_pde_mse", "arena_pde_mse", "dataset_bc_mse", "arena_bc_mse")
                )
                < 1e-20
            )
            rows.append(m)
            allfields.append(d)
    assert len(rows) == 16 and sum(g["status"] == "passed" for g in r["gates"]) == 240
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        "configuration_id": np.arange(16),
        "Re": np.array([m["Re"] for m in rows]),
        **{
            k: np.stack([d[k] for d in allfields])
            for k in ("x", "y", "u", "v", "p", "boundary_x", "boundary_target")
        },
    }
    np.savez_compressed(dest / "data.npz", **{"reference__" + k: v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in e.items():
            z.writestr(k, b)
            members.append({"name": k, "sha256": sha(b), "size": len(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.mathematical_kovasznay_archive/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "source_archive_sha256": RAW,
            "original_report_sha256": REPORT,
            "original_dataset_sha256": c["dataset"]["dataset_sha256"],
            "original_report_verdict": "REVIEW",
            "geometry": "Actual dimensionless 65x65 analytical grid and boundary samples, no physical CAD",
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
        "title": "Original dimensionless Kovasznay mathematical analytical reference",
        "description": "Sixteen actual analytical parameter groups (65×65 fields u,v,p), actual original boundary target arrays, independent finite-difference sampling on 33/65/129 grids. Pressure gauge and full pressure-label protocols remain distinct. No learned model or CFD run.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original mathematical REVIEW; exact independent analytical and finite-difference/flux numerical replay. No industrial/physical validation.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 16,
                "description": "Sixteen actual original analytical parameter groups; no training",
            }
        },
        "split_rule": "Deterministic analytical reference only",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original dimensionless mathematical field, coordinate or boundary target",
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
    print(NAME, "16 original analytical and 48 finite difference reference evaluations verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "catalog", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.catalog, a.out)
