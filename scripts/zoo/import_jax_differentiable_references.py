"""Stage exact native dimensionless Diffrax and Optimistix numerical reference outputs."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_supplementary_contracts import BAD, arrays, dump, metadata, sha


def stage(root, out):
    p = next(root.glob("*.zip"))
    c = json.loads((root / "jax_native_catalog.json").read_text())
    digest = sha(p.read_bytes())
    assert digest == c["final_archive_sha256"]
    with zipfile.ZipFile(p) as z:
        e = {
            n: z.read(n) for n in z.namelist() if n.startswith("campaign/") and not n.endswith("/")
        }
    for n, m in c["files"].items():
        assert sha(e[n]) == m["sha256"] and len(e[n]) == m["bytes"]
    assert e["campaign/numerical_evidence.png"] == (root / "numerical_evidence.png").read_bytes()
    r = json.loads(e["campaign/report.json"])
    assert r["status"] == c["veriphysics"] == "REJECT"
    refs = arrays(e["campaign/independent_references.npz"])
    normal = {}
    splits = {}
    for i, row in enumerate(r["ode"]):
        a = arrays(e[f"campaign/ode_{i}.npz"])
        np.testing.assert_array_equal(a["t"], refs["ode_t"])
        np.testing.assert_allclose(
            abs(a["state_0000"] - refs["ode_exact"]).max(), row["absolute_error"], rtol=1e-12
        )
        np.testing.assert_allclose(
            abs(a["state_0000"] - refs["ode_dop853"][:, 0]).max(),
            row["independent_dop853_error"],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            abs(a["state_0000"] + a["state_0001"] - 1).max(), row["invariant_error"], atol=1e-15
        )
        k = f"ode_{i}"
        splits[k] = {
            "n": 61,
            "description": "Original native time trajectory at one declared tolerance",
        }
        for n, v in {**a, "exact": refs["ode_exact"], "independent": refs["ode_dop853"]}.items():
            normal[k + "__" + n] = v
    stiff = arrays(e["campaign/stiff.npz"])
    np.testing.assert_array_equal(stiff["t"], refs["stiff_t"])
    np.testing.assert_allclose(
        abs(stiff["state_0000"] - refs["stiff_radau"]).max(), r["stiff_radau_error"], rtol=1e-12
    )
    splits["stiff"] = {
        "n": 41,
        "description": "Stiff native Kvaerno5 vs independent Radau; failed original tolerance retained",
    }
    for n, v in {**stiff, "independent": refs["stiff_radau"]}.items():
        normal["stiff__" + n] = v
    root_a = arrays(e["campaign/root.npz"])
    values = np.array([root_a["value_0000"], root_a["value_0001"]])
    residual = np.array([root_a["residual_0000"], root_a["residual_0001"]])
    np.testing.assert_allclose(
        values, [r["root"]["value"]["x"], r["root"]["value"]["z"]], rtol=1e-12
    )
    np.testing.assert_allclose(abs(residual).max(), r["root"]["residual"], atol=1e-15)
    splits["root"] = {
        "n": 2,
        "description": "Actual numerical root vector components, not statistical samples",
    }
    normal["root__solution"] = values
    normal["root__residual"] = residual
    a = arrays(e["campaign/least_squares.npz"])
    np.testing.assert_allclose(a["value_0000"], r["least_squares"]["value"], rtol=1e-12)
    prediction = refs["ls_design"] @ a["value_0000"]
    np.testing.assert_allclose(prediction - refs["ls_targets"], a["residual_0000"], atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(a["residual_0000"]), r["least_squares"]["residual_norm"], rtol=1e-12
    )
    np.testing.assert_allclose(
        abs(refs["ls_design"].T @ a["residual_0000"]).max(),
        r["least_squares"]["normal_equation_error"],
        atol=1e-12,
    )
    splits["least_squares"] = {
        "n": 5,
        "description": "Actual fixed numerical regression system rows, not a trained neural model or generalization test",
    }
    for n, v in {
        "design": refs["ls_design"],
        "target": refs["ls_targets"],
        "prediction": prediction,
        "residual": a["residual_0000"],
        "implicit_gradient": refs["ls_gradient"],
    }.items():
        normal["least_squares__" + n] = v
    assert not any(m in v for m in BAD for v in e.values())
    e["source_provenance.json"] = json.dumps(
        {
            "source_commit": c["source"]["head"],
            "original_raw_sha256": c["raw_sha256"],
            "final_archive_sha256": digest,
            "providers": c["providers"],
            "provider_license": c["provider_license"],
            "limits": c["limits"],
            "tests": c["tests"],
        },
        indent=2,
    ).encode()
    card = {
        "source_commit": c["source"]["head"],
        "files": [{"name": n, **m} for n, m in c["files"].items()],
    }
    name = "campaign_jax_diffrax_optimistix_numerical_data"
    m = metadata(
        out,
        name,
        4009,
        card,
        e,
        digest,
        normal,
        splits,
        "Native Diffrax and Optimistix mathematical numerical references",
        "Actual native PyTree ODE trajectories, stiff scalar, implicit nonlinear root and least-squares numerical results, independent analytic/SciPy reference, original stiff tolerance REJECT retained. No trained neural model, no physical qualification.",
        "Original REJECT; replayed ODE/independent/invariant errors, stiff full-grid error, root values/residual, least-squares residual and normal equation. Original gradient and provider status retained; no neural training or physical approval.",
        extra={
            "tags": ["experimental", "numerical-reference"],
            "backend_license": c["provider_license"],
            "split_rule": "Distinct original numerical problems and tolerances; no generalization split",
        },
    )
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {name: m}})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.root, a.out)
