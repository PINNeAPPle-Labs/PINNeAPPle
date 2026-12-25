"""Verify and stage original abstract mathematical quadrature data (no model)."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_abstract_box_divergence_data"
SOURCE = "a1ab07f430ad0545309e0545c1862fc2c6f2aed8"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3966"
DATA_SHA = "1264a54bac664df248ebcd9a42f7b1f72ed50e03ed9aaa076536d8b6d0d6b455"

# Original source mathematics, reproduced from the pinned study, to test all numerical arrays.
SEED = 13817
LEVELS = (4, 8, 16, 32)


def f(x, y, z, c):
    a, b, d, e, g, h = c
    return (a * x**3 + b * x * y * y, d * y**3 + e * y * z * z, g * z**3 + h * z * x * x)


def divergence(x, y, z, c):
    a, b, d, e, g, h = c
    return (3 * a + h) * x * x + (3 * d + b) * y * y + (3 * g + e) * z * z


def exact(bounds, c):
    """Independent analytic volume moments of a polynomial on a box."""
    lo, hi = np.asarray(bounds)
    w = hi - lo
    moments = (hi**3 - lo**3) / 3
    a, b, d, e, g, h = c
    return float(
        (3 * a + h) * moments[0] * w[1] * w[2]
        + (3 * d + b) * moments[1] * w[0] * w[2]
        + (3 * g + e) * moments[2] * w[0] * w[1]
    )


def volume(bounds, c, n):
    lo, hi = np.asarray(bounds)
    spacing = (hi - lo) / n
    mid = [lo[i] + (np.arange(n) + 0.5) * spacing[i] for i in range(3)]
    x, y, z = np.meshgrid(*mid, indexing="ij")
    return float(np.sum(divergence(x, y, z, c)) * np.prod(spacing))


def surface(bounds, c, n):
    """Independent signed face integrals from vector component evaluation."""
    lo, hi = np.asarray(bounds)
    spacing = (hi - lo) / n
    mid = [lo[i] + (np.arange(n) + 0.5) * spacing[i] for i in range(3)]
    total = 0.0
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        grids = np.meshgrid(mid[other[0]], mid[other[1]], indexing="ij")
        for face, sign in ((lo, -1), (hi, 1)):
            point = [None] * 3
            point[axis] = np.full_like(grids[0], face[axis])
            point[other[0]], point[other[1]] = grids
            total += sign * np.sum(f(*point, c)[axis]) * spacing[other[0]] * spacing[other[1]]
    return float(total)


def generate():
    rng = np.random.default_rng(SEED)
    lo = rng.uniform(-0.6, 0.1, (20, 3))
    hi = lo + rng.uniform(0.5, 1.5, (20, 3))
    bounds = np.stack([lo, hi], axis=1)
    coefficients = rng.uniform(0.2, 1.2, (20, 6))
    exact_values = np.array([exact(b, c) for b, c in zip(bounds, coefficients, strict=True)])
    volumes = np.array(
        [[volume(b, c, n) for n in LEVELS] for b, c in zip(bounds, coefficients, strict=True)]
    )
    surfaces = np.array(
        [[surface(b, c, n) for n in LEVELS] for b, c in zip(bounds, coefficients, strict=True)]
    )
    return dict(
        bounds=bounds,
        coefficients=coefficients,
        levels=np.array(LEVELS),
        exact=exact_values,
        volume=volumes,
        surface=surfaces,
        volume_relative_error=np.abs(volumes - exact_values[:, None]) / exact_values[:, None],
        surface_relative_error=np.abs(surfaces - exact_values[:, None]) / exact_values[:, None],
        theorem_residual=np.abs(surfaces - volumes) / exact_values[:, None],
    )


def stage(compact, raw, out):
    src = read_zip(compact)
    d = arrays(raw.read_bytes())
    report = json.loads(src["report.json"])
    assert (
        raw.read_bytes() == src["quadrature.npz"]
        and sha(raw.read_bytes()) == DATA_SHA == report["sha256"]
    )
    assert report["decision"] == "REVIEW"
    regen = generate()
    for k, v in regen.items():
        np.testing.assert_allclose(d[k], v, atol=1e-12, rtol=1e-12)
    for k, v in report["metrics"].items():
        e = d[k]
        np.testing.assert_allclose(e.mean(0), v["mean"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(e.max(0), v["max"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(
            np.log2(e[:, :-1] / e[:, 1:]).min(), v["min_order"], atol=1e-12, rtol=1e-12
        )
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        "configuration_id": np.arange(20),
        "levels": np.broadcast_to(d["levels"], (20, 4)),
        **{k: v for k, v in d.items() if k != "levels"},
    }
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("quadrature.npz", "report.json", "quadrature.png"):
            b = src[k]
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.quadrature_research/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA_SHA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "geometry": "Actual abstract mathematical box bounds; no physical CAD",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
            "omissions": ["Execution logs excluded from public compact archive"],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    m = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original abstract box divergence quadrature dataset",
        "description": "20 pure mathematical boxes and four quadrature resolutions, 80 independent surface-volume pairs with exact analytic moments. No training or physical device.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; mathematical convergence, not physical validation",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical", "quadrature"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 20,
                "description": "All original numerical configurations; no fit or learned model",
            }
        },
        "split_rule": "No statistical training or validation split; deterministic mathematical reference only",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original dimensionless numerical field, box bounds or convergence evidence",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": spec,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: m}})
    print(NAME, DATA_SHA, report["metrics"]["theorem_residual"]["min_order"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.out)
