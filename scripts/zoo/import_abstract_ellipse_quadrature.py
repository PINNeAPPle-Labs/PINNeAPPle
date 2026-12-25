"""Verify and stage original abstract mathematical quadrature data (no model)."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_abstract_ellipse_quadrature_data"
SOURCE = "43af295808ea7b9bdcec80a9e792f599ca36de1d"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3965"
DATA_SHA = "d68ddd7cf836b3406d273058f38696cbeb634b7daab48b32279758699e4164a1"

# Original source mathematics, reproduced from the pinned study, to test all numerical arrays.
SEED = 12817
LEVELS = (16, 32, 64, 128)


def vertices(center, axes, angle, n):
    """Abstract ellipse polygon, counterclockwise."""
    t = np.arange(n) * 2 * np.pi / n
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.asarray(center) + np.column_stack([axes[0] * np.cos(t), axes[1] * np.sin(t)]) @ rot.T


def vector_field(points, a, b):
    """Dimensionless polynomial (P,Q)=(-y,x)(a+b(x²+y²))."""
    x, y = np.moveaxis(np.asarray(points), -1, 0)
    f = a + b * (x * x + y * y)
    return np.stack([-y * f, x * f], axis=-1)


def line_integral(poly, a, b):
    """Two-point Gaussian integration along every straight polygon edge."""
    p = np.asarray(poly)
    edge = np.roll(p, -1, axis=0) - p
    q = (0.5 - np.sqrt(1 / 12), 0.5 + np.sqrt(1 / 12))
    return float(sum(np.sum(vector_field(p + t * edge, a, b) * edge) / 2 for t in q))


def polygon_green(poly, a, b):
    """Independent exact signed area and second moments via shoelace formulas."""
    p = np.asarray(poly)
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = 0.5 * cross.sum()
    second = (
        np.sum(cross * (np.sum(p * p, axis=1) + np.sum(p * q, axis=1) + np.sum(q * q, axis=1))) / 12
    )
    return float(2 * a * area + 4 * b * second)


def ellipse_exact(center, axes, a, b):
    """Closed-form exact smooth-ellipse integral by integrating polynomial curl."""
    area = np.pi * axes[0] * axes[1]
    radial_moment = area * (
        np.asarray(center) @ np.asarray(center) + (axes[0] ** 2 + axes[1] ** 2) / 4
    )
    return float(2 * a * area + 4 * b * radial_moment)


def generate():
    rng = np.random.default_rng(SEED)
    params = np.column_stack(
        [
            rng.uniform(-0.3, 0.3, (20, 2)),
            rng.uniform(0.6, 1.5, (20, 2)),
            rng.uniform(0, np.pi, 20),
            rng.uniform(0.4, 1.2, 20),
            rng.uniform(0.1, 0.7, 20),
        ]
    )
    values, errors, green, reverse = [], [], [], []
    all_poly = {n: [] for n in LEVELS}
    for row in params:
        center, axes, angle, a, b = row[:2], row[2:4], row[4], row[5], row[6]
        truth = ellipse_exact(center, axes, a, b)
        v, e, g, r = [], [], [], []
        for n in LEVELS:
            poly = vertices(center, axes, angle, n)
            all_poly[n].append(poly)
            numerical = line_integral(poly, a, b)
            v.append(numerical)
            e.append(abs(numerical - truth) / abs(truth))
            g.append(abs(numerical - polygon_green(poly, a, b)))
            r.append(abs(numerical + line_integral(poly[::-1], a, b)))
        values.append(v)
        errors.append(e)
        green.append(g)
        reverse.append(r)
    return dict(
        params=params,
        levels=np.asarray(LEVELS),
        values=np.asarray(values),
        relative_error=np.asarray(errors),
        green_error=np.asarray(green),
        orientation_error=np.asarray(reverse),
        **{f"vertices_{n}": np.asarray(polys) for n, polys in all_poly.items()},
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
    e = d["relative_error"]
    for k, v in (
        ("mean_relative_errors", e.mean(0)),
        ("max_relative_errors", e.max(0)),
        ("min_observed_order", np.log2(e[:, :-1] / e[:, 1:]).min()),
        ("max_green_error", d["green_error"].max()),
        ("max_orientation_error", d["orientation_error"].max()),
    ):
        np.testing.assert_allclose(v, report[k], rtol=1e-12, atol=1e-12)
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        "configuration_id": np.arange(20),
        "parameters": d["params"],
        "levels": np.broadcast_to(d["levels"], (20, 4)),
        **{k: v for k, v in d.items() if k not in ("params", "levels")},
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
            "geometry": "Actual abstract dimensionless polygon vertices; no physical CAD",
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
        "title": "Original abstract ellipse polygon quadrature dataset",
        "description": "20 pure mathematical configurations and actual four polygon resolutions, 80 line integrals, exact Green identity and orientation checks. No training or physical device.",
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
                "description": "Original dimensionless numerical field, polygon coordinates or convergence evidence",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": spec,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: m}})
    print(NAME, DATA_SHA, report["min_observed_order"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("compact", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.out)
