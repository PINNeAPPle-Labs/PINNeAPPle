"""Stage exact original abstract endpoint-weighted polynomial quadrature."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip
from scipy.special import beta

NAME = "campaign_abstract_endpoint_weight_quadrature_data"
SOURCE = "dad98a96e4a5185e396e963622db7dd45ea19aa4"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3974"
DATA_SHA = "f215bc0ac138f251527a0bf66a32b19302d6f0d20b5e33f944f629f266b84612"

SEED = 16317


def exact_moments(coeff):
    """Independent beta-integral moments for polynomials on [-1,1]."""
    coeff = np.asarray(coeff, dtype=float)
    if coeff.ndim != 1 or not np.all(np.isfinite(coeff)) or len(coeff) == 0:
        raise ValueError("finite polynomial vector required")
    return float(sum(c * beta((k + 1) / 2, 1.5) for k, c in enumerate(coeff) if k % 2 == 0))


def integrate(coeff, n):
    """Three different quadratures for dimensionless sqrt(1-x²) weight."""
    if n < 1:
        raise ValueError("positive order required")
    x, w = np.polynomial.legendre.leggauss(n)

    def f(q):
        return np.polynomial.polynomial.polyval(q, coeff)

    direct = float(np.dot(w, f(x) * np.sqrt(1 - x * x)))
    theta = (x + 1) * np.pi / 2
    mapped = float(np.dot(w, f(np.cos(theta)) * np.sin(theta) ** 2) * np.pi / 2)
    theta_c = np.arange(1, n + 1) * np.pi / (n + 1)
    weighted = float(np.dot(np.sin(theta_c) ** 2, f(np.cos(theta_c))) * np.pi / (n + 1))
    return np.array([direct, mapped, weighted])


def stage(compact, raw, out):
    src = read_zip(compact)
    d = arrays(raw.read_bytes())
    report = json.loads(src["report.json"])
    assert (
        src["dataset.npz"] == raw.read_bytes()
        and sha(raw.read_bytes()) == DATA_SHA == report["sha256"]
        and report["decision"] == "REVIEW"
    )
    rng = np.random.default_rng(SEED)
    coeff = rng.uniform(-1, 1, (20, 9))
    coeff[:, 0] += 2
    np.testing.assert_array_equal(coeff, d["coefficients"])
    truth = np.array([exact_moments(c) for c in coeff])
    values = np.array([[integrate(c, int(n)) for n in d["levels"]] for c in coeff])
    errors = abs(values - truth[:, None, None])
    for a, b in (
        (truth, d["truth"]),
        (values, d["estimates"]),
        (errors, d["errors"]),
        (errors.mean(0), report["mean_error"]),
        (errors.max(0), report["max_error"]),
    ):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        "configuration_id": np.arange(20),
        "levels": np.broadcast_to(d["levels"], (20, 5)),
        **{k: v for k, v in d.items() if k != "levels"},
    }
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k in ("dataset.npz", "report.json", "quadrature.png"):
            b = src[k]
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.endpoint_quadrature_research/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_dataset_sha256": DATA_SHA,
            "source_archive_sha256": sha(compact.read_bytes()),
            "members": members,
            "geometry": None,
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    dspec = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original abstract endpoint-weighted polynomial quadrature reference",
        "description": "20 actual dimensionless polynomial configurations, five orders, three quadrature methods, 300 genuine evaluations and independent beta moments. No learned model or physical geometry.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; mathematical exactness and convergence only",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "mathematical", "quadrature"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 20,
                "description": "All original mathematical configurations, no model fitting",
            }
        },
        "split_rule": "Deterministic reference only, no learning split",
        "columns": {
            k: {
                "unit": "1",
                "dtype": str(v.dtype),
                "description": "Original dimensionless numerical parameter or measurement",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": spec,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: dspec}})
    print(NAME, DATA_SHA, float(errors[:, 1:, 2].max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "raw", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.raw, a.out)
