"""Archive exact original fixed civil road-car transient numerical diagnostics."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from import_double_well_forecast import BAD, arrays, dump, sha
from import_lorenz_forecasts import read_zip

NAME = "campaign_civil_roadcar_lbm_reference_data"
SOURCE = "787bbc3e90c436cf9367db3acb649c2161555366"
PR = "https://github.com/PINNeAPPle-Labs/PINNeAPPle/pull/3992"
RAW = "00c3fa5261833bca8b20559912c6ca0365fa0dba25b6ff8408235a73e9d3a46d"


def stage(compact, native, out):
    s = read_zip(compact)
    r = json.loads(s["report.json"])
    assert r["decision"] == "REJECT" and sha(native.read_bytes()) == RAW
    evidence = {}
    orig = {}
    with zipfile.ZipFile(native) as z:
        for path, h in r["file_sha256"].items():
            b = z.read("campaign/" + path)
            assert sha(b) == h
            assert not any(t in b for t in BAD)
            evidence["campaign/" + path] = b
            orig["campaign/" + path] = h
        for m in r["levels"]:
            prefix = f"campaign/level{m['level']}/"
            assert json.loads(evidence[prefix + "metrics.json"]) == m
            setting = json.loads(evidence[prefix + "settings.json"])["plan"]
            a = arrays(evidence[prefix + f"step_{m['steps']}.npz"])
            g = arrays(evidence[prefix + "original_geometry.npz"])
            delta = arrays(evidence[prefix + "boundary_population_delta.npz"])["delta"]
            mask = a["body_mask"]
            rho = a["rho"]
            u = a["u"]
            fmask = a["flags"] == 0
            speed = a["speed_ratio"]
            assert mask.shape == tuple(m["shape"]) and u.shape == (3, *mask.shape)
            assert (
                g["body_vertices"].shape == (22402, 3)
                and g["body_faces"].shape == (44800, 3)
                and g["wheels_faces"].shape == (2688, 3)
            )
            np.testing.assert_allclose(
                np.linalg.norm(u, axis=0) / setting["u_lattice"], speed, rtol=1e-5, atol=1e-6
            )
            fx = rho * u[0]
            fin = np.sum(fx[0][fmask[0]], dtype=np.float64)
            fout = np.sum(fx[-1][fmask[-1]], dtype=np.float64)
            bound = float(sum(delta))
            mass_res = (
                abs(m["final_fluid_population_mass"] - m["initial_fluid_population_mass"] - bound)
                / m["initial_fluid_population_mass"]
            )
            coords = setting["origin"][0] + (np.arange(mask.shape[0]) + 0.5) * setting["dx"]
            hi = max(g["body_vertices"][:, 0].max(), g["wheels_vertices"][:, 0].max())
            length = setting["dx"] * setting["cells_per_length"]
            region = (
                (coords[:, None, None] > hi) & (coords[:, None, None] < hi + 0.5 * length) & fmask
            )
            vals = {
                "body_cells": mask.sum(),
                "body_voxel_volume_m3": mask.sum() * setting["dx"] ** 3,
                "max_mach": speed[fmask].max() * setting["u_lattice"] * np.sqrt(3),
                "rho_range": [rho[fmask].min(), rho[fmask].max()],
                "solid_speed_max": speed[mask].max(),
                "open_boundary_population_reset_delta": bound,
                "nonboundary_mass_residual": mass_res,
                "axial_flux_in_proxy": fin,
                "axial_flux_out_proxy": fout,
                "axial_flux_proxy_relative_difference": abs(fin - fout) / abs(fin),
                "near_wake_speed_mean_ratio": speed[region].mean(),
            }
            for k, v in vals.items():
                np.testing.assert_allclose(v, m[k], rtol=1e-9, atol=1e-12)
            for item in m["snapshots"]:
                d = arrays(evidence[prefix + f"step_{item['step']}.npz"])
                assert (
                    d["rho"].shape == mask.shape
                    and d["q_normalized"].shape == mask.shape
                    and np.array_equal(d["body_mask"], mask)
                )
        for k, v in r["last_grid_sensitivity"].items():
            np.testing.assert_allclose(
                abs(r["levels"][-1][k] / r["levels"][-2][k] - 1), v, rtol=1e-12
            )
    evidence.update({k: s[k] for k in ("report.json", "carro.png")})
    evidence["native_archive_manifest.json"] = (
        json.dumps(
            {
                "source_archive_sha256": RAW,
                "original_member_hashes": orig,
                "omissions": "No original nonempty geometry, native snapshot, settings, boundary ledger or metrics omitted.",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    dest = out / "assets/datasets" / NAME
    dest.mkdir(parents=True)
    cols = {
        k: np.asarray([m[k] for m in r["levels"]])
        for k in (
            "level",
            "shape",
            "cells",
            "body_cells",
            "body_voxel_volume_m3",
            "steps",
            "convective_age",
            "lattice_Re",
            "lattice_nu",
            "max_mach",
            "rho_range",
            "solid_speed_max",
            "initial_fluid_population_mass",
            "final_fluid_population_mass",
            "open_boundary_population_reset_delta",
            "nonboundary_mass_residual",
            "axial_flux_in_proxy",
            "axial_flux_out_proxy",
            "axial_flux_proxy_relative_difference",
            "near_wake_speed_mean_ratio",
            "origin",
            "dx_m",
        )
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
            "schema": "pinneapple.civil_roadcar_lbm_archive/1",
            "members": members,
            "source_pr": PR,
            "source_commit": SOURCE,
            "native_archive_sha256": RAW,
            "source_archive_sha256": sha(compact.read_bytes()),
            "original_report_verdict": "REJECT",
            "geometry": "Original closed triangulated procedural civilian road-car body and wheels, actual 3 lattice masks, not CAD",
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
        "title": "Original fixed civil road-car low-lattice-Re transient numerical reference",
        "description": "Three actual D3Q19 numerical grids with two snapshots each and original procedural body/wheel triangulation, masks, rho/u/Q and population reset ledger. REJECT, neither steady nor actual road Reynolds validation.",
        "license": "Apache-2.0",
        "source": PR,
        "citation": PR,
        "verification": "Original REJECT, independent exact field, flux-proxy, mass ledger and mesh sensitivity numerical replay, no experimental qualification.",
        "experimental": True,
        "tabular": True,
        "tags": ["experimental", "civil", "geometry"],
        "hf_repo": "PINNeAPPle-Labs/" + NAME.replace("_", "-"),
        "repo_type": "dataset",
        "splits": {
            "reference": {
                "n": 3,
                "description": "Original numerical mesh-level records, no training",
            }
        },
        "split_rule": "Original three matched convective-age numerical levels",
        "columns": {
            k: {
                "unit": "m"
                if k in ("origin", "dx_m")
                else "m^3"
                if k == "body_voxel_volume_m3"
                else "1",
                "dtype": str(v.dtype),
                "description": "Original numerical mesh and diagnostic metric",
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
    for k in ("compact", "native", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.compact, a.native, a.out)
