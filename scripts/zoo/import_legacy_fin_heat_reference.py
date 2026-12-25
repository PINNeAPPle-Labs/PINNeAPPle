"""Stage exact original serial steady fin thermal reference and native fields."""

import argparse
import itertools
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha

NAME = "campaign_civil_legacy_fin_heat_reference_data"
SOURCE = "6d1c2c422b9a8aff11a62aad049955d97bfdf896"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3983"
REPORT = "070d89658ffe99a32a2b0ef037d0788f5e06fb971c8474bdf68a4969993091c4"

L, W, T, K, H, TB, TI = 0.1, 0.02, 0.004, 200.0, 50.0, 100.0, 20.0
TIERS = ((25, 2, 1), (50, 4, 2), (100, 8, 4))
SIGNS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)


def analytic(x):
    m = np.sqrt(H * 2 * (W + T) / (K * W * T))
    hk = H / (m * K)
    return TI + (TB - TI) * (np.cosh(m * (L - x)) + hk * np.sinh(m * (L - x))) / (
        np.cosh(m * L) + hk * np.sinh(m * L)
    )


def thermal_ledger(nodes, elements, film_faces, temperature, base, shape):
    """Independent trilinear weak residual from actual native temperature field."""
    widths = np.array([L, W, T]) / np.array(shape)
    ke = np.zeros((8, 8))
    for q in itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        deriv = np.empty((8, 3))
        for j in range(3):
            other = [i for i in range(3) if i != j]
            deriv[:, j] = (
                SIGNS[:, j] * np.prod((1 + SIGNS[:, other] * np.asarray(q)[other]), axis=1) / 8
            )
        grad = deriv * 2 / widths
        ke += K * grad @ grad.T * np.prod(widths) / 8
    residual = np.zeros(len(nodes))
    # Native FRD temperature output uses six significant digits. Known prescribed
    # values are exact; free-node uncertainty is half the final decimal digit.
    uncertainty = 0.5 * 10.0 ** (np.floor(np.log10(np.maximum(abs(temperature), 1e-30))) - 5)
    uncertainty[base] = 0
    rounding_bound = np.zeros(len(nodes))
    np.add.at(rounding_bound, elements.ravel(), (uncertainty[elements] @ abs(ke).T).ravel())
    np.add.at(residual, elements.ravel(), (temperature[elements] @ ke.T).ravel())
    mass = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36
    area = np.linalg.norm(
        np.cross(
            nodes[film_faces[:, 1]] - nodes[film_faces[:, 0]],
            nodes[film_faces[:, 3]] - nodes[film_faces[:, 0]],
        ),
        axis=1,
    )
    conv = H * area[:, None] * ((temperature[film_faces] - TI) @ mass.T)
    np.add.at(residual, film_faces.ravel(), conv.ravel())
    np.add.at(
        rounding_bound,
        film_faces.ravel(),
        (H * area[:, None] * (uncertainty[film_faces] @ mass.T)).ravel(),
    )
    qout = float(conv.sum())
    qbase = float(residual[base].sum())
    free = np.ones(len(nodes), bool)
    free[base] = False
    return {
        "base_assembly_W": qbase,
        "film_integral_W": qout,
        "energy_relative_error": abs(qbase - qout) / qout,
        "free_residual_l1_W": float(abs(residual[free]).sum()),
        "free_residual_l1_relative": float(abs(residual[free]).sum() / qout),
        "free_residual_max_W": float(abs(residual[free]).max()),
        "free_residual_rounding_bound_max_W": float(rounding_bound[free].max()),
        "free_residual_excess_over_rounding_bound_W": float(
            np.maximum(abs(residual[free]) - rounding_bound[free], 0).max()
        ),
    }


def stage(compact, native, out):
    with zipfile.ZipFile(compact) as z:
        rb = z.read("campaign/report.json")
        plot = z.read("campaign/fin.png")
    r = json.loads(rb)
    assert sha(rb) == REPORT and r["decision"] == "REVIEW"
    evidence = {"report.json": rb, "fin.png": plot}
    original = {}
    rows = []
    with zipfile.ZipFile(native) as z:
        for n, digest in r["file_sha256"].items():
            assert sha(z.read("campaign/" + n)) == digest
        for i, m in enumerate(r["tiers"]):
            base = f"campaign/tier{i}/"
            v = arrays(z.read(base + "fields.npz"))
            c = json.loads(z.read(base + "settings.json"))
            assert m == json.loads(z.read(base + "metrics.json"))
            x = v["coords"]
            u = v["temperature"]
            truth = analytic(x[:, 0])
            tip = x[:, 0] > L - 1e-9
            np.testing.assert_array_equal(truth, v["analytic_temperature"])
            assert v["native_flux"].shape == x.shape and v["elements"].shape == (m["elements"], 8)
            vals = {
                "temperature_min_C": u.min(),
                "temperature_max_C": u.max(),
                "base_error_C": abs(u[v["base_nodes"]] - TB).max(),
                "tip_C": u[tip].mean(),
                "analytic_tip_C": truth[tip].mean(),
                "analytic_relative_l2": np.linalg.norm(u - truth) / np.linalg.norm(truth - TI),
                **thermal_ledger(x, v["elements"], v["film_faces"], u, v["base_nodes"], c["shape"]),
            }
            for k, w in vals.items():
                np.testing.assert_allclose(w, m[k], rtol=1e-10, atol=1e-12)
            rows.append(
                {
                    "tier": np.full(len(x), i),
                    "node_id": np.arange(len(x)),
                    "coords_m": x,
                    "temperature_C": u,
                    "analytic_temperature_C": truth,
                    "native_flux": v["native_flux"],
                }
            )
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
            original[n] = sha(b)
            evidence[n] = b
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": sha(native.read_bytes()),
                "original_member_hashes": original,
                "source_report_file_sha256": r["file_sha256"],
                "omissions": "empty files only; original fields, native FLUX, decks and logs retained",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    np.savez_compressed(dest / "data.npz", **{f"reference__{k}": v for k, v in cols.items()})
    members = []
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for k, b in evidence.items():
            assert not any(t in b for t in BAD)
            z.writestr(k, b)
            members.append({"name": k, "size": len(b), "sha256": sha(b)})
    dump(
        dest / "evidence.json",
        {
            "schema": "pinneapple.civil_legacy_fin_reference/1",
            "source_pr": PR,
            "source_commit": SOURCE,
            "original_report_sha256": REPORT,
            "source_archive_sha256": sha(compact.read_bytes()),
            "native_archive_sha256": sha(native.read_bytes()),
            "members": members,
            "geometry": "Three actual C3D8 meshes with original 3D temperature/FLUX field, film faces, prescribed nodes; no CAD solid",
            "original_report_verdict": "REVIEW",
            "publication_blockers": [],
        },
    )
    spec = {
        f.name: {"sha256": sha(f.read_bytes()), "size": f.stat().st_size} for f in dest.iterdir()
    }
    units = {
        "coords_m": "m",
        "temperature_C": "degC",
        "analytic_temperature_C": "degC",
        "native_flux": "W/m^2",
    }
    ds = {
        "version": "0.1.0",
        "revision": "v0.1.0",
        "published": False,
        "research_only": True,
        "source_pr": PR,
        "source_commit": SOURCE,
        "title": "Original actual civil steady fin 3D native thermal verification",
        "description": "Original 50/400/3200 cell C3D8 thermal grids with 5466 actual original nodal T/FLUX/analytical values, independent original weak conduction/Robin energy residual and FRD output rounding envelope. No learned model or experimental qualification.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REVIEW; original numerical checks, no physical verification",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil-thermal"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 5466,
                "description": "Three original numerical mesh refinements, no fit",
            }
        },
        "split_rule": "Native numerical reference only",
        "columns": {
            k: {
                "unit": units.get(k, "1"),
                "dtype": str(v.dtype),
                "description": "Original numerical node/thermal measurement or grid index",
            }
            for k, v in cols.items()
        },
        "publication_blockers": [],
        "files": spec,
    }
    dump(out / "manifest.fragment.json", {"models": {}, "datasets": {NAME: ds}})
    print(NAME, REPORT, len(original), len(cols["tier"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
