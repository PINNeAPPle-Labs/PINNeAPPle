"""The CalculiX campaign: N designs meshed and solved by ``ccx``, each turned into one grid sample.

    from pinneapple_simulation.pipelines.usd_structural_surrogate import DesignSpace, build_campaign
    space = DesignSpace.from_interface()
    summary = build_campaign(space, 24, "runs/campaign", element_size=0.022, grid_n=(40, 40, 56), parallel=6)

One process per design (``ccx`` is single-job). Every sample is ``<out>/samples/sample_XXX.npz`` holding

``design``      (4,)          the four design variables, in metres
``occupancy``   (nx,ny,nz)    which cells are inside the part
``u``           (nx,ny,nz,3)  displacement on the grid, metres under the reference load
``vm``          (nx,ny,nz)    von Mises on the grid, pascals under the reference load
``nodes``/``elements``/``u_nodes``/``vm_nodes``
                              the finite-element result the grid was sampled from, kept so a prediction can be
                              checked against the solver at the nodes themselves and not only through the grid

and ``<out>/manifest.json`` records the design space, the asset, the solver settings and per-sample timings. A run
that already has a sample is skipped, so a campaign can be resumed after an interruption.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .design import DesignSpace, run_design
from .evidence import FIELDS as DIGEST_FIELDS
from .evidence import data_digest
from .grid import GridSpec, fill_outside, rasterize_barycentric, sample_field
from .grid import occupancy as grid_occupancy

__all__ = ["build_campaign", "load_samples", "dataset_card", "default_grid"]


def default_grid(space: DesignSpace) -> GridSpec:
    """The fixed window that holds every design of ``space``, with half a plate radius of margin.

    The box is fixed for the whole family -- that is what makes every sample land on the same lattice -- and sized
    from the space's own bounds (the tallest ``h``, the largest flare) rather than from one design.
    """
    r_plate = space.plate_diameter / 2.0
    r_flare = space.bounds["r"][1] + space.bounds["dc"][1] / 2.0
    rad = max(r_plate, r_flare)
    pad = 0.08 * rad
    # At least two cell spacings across the thinnest base plate. Coarser
    # user grids can still be assessed explicitly but are not the default.
    grid = GridSpec.around([-rad - pad, -rad - pad, 0.0],
                           [rad + pad, rad + pad, space.bounds["h"][1] + pad * 0.5],
                           n=[40, 40, 56])
    nz = max(grid.n[2], int(np.ceil(2*grid.size[2]/space.bounds["t"][0])))
    return GridSpec(grid.origin, grid.size, (grid.n[0],grid.n[1],nz))


def _worker(job: dict[str, Any]) -> dict[str, Any]:
    """One design: mesh, solve, sample onto the grid, save. Runs in its own process."""
    t0 = time.time()
    out = Path(job["out"])
    tag = job["tag"]
    path = out / "samples" / f"sample_{tag}.npz"
    try:
        res = run_design(job["design"], str(out / "work" / tag), element_size=job["element_size"],
                         order=job["order"], threads=job["threads"], keep=True,
                         plate_diameter=job["plate_diameter"], load_n=job["load_n"])
        grid = GridSpec.from_dict(job["grid"])
        occ = grid_occupancy(res["nodes"], res["elements"], grid, res["element_type"])
        if not np.any(occ) or not np.all(grid.contains(res["nodes"])):
            raise RuntimeError("mesh is outside the sampling grid or occupancy is empty")
        u = fill_outside(rasterize_barycentric(res["nodes"], res["u"], grid, res["elements"],
                                               res["element_type"], inside=occ, require_inside_coverage=True), occ, grid)
        vm = fill_outside(rasterize_barycentric(res["nodes"], res["von_mises"], grid, res["elements"],
                                                res["element_type"], inside=occ, require_inside_coverage=True), occ, grid)
        if not np.isfinite(u).all() or not np.isfinite(vm).all() or np.any(vm < 0):
            raise RuntimeError("invalid interpolated fields")
        centers = grid.centers()
        t, dc, radius, h = (float(job["design"][k]) for k in ("t","dc","r","h"))
        z = centers[:,2]
        rc, rf = dc/2, dc/2 + radius
        r_at = np.where(z < t, job["plate_diameter"]/2,
                       np.where(z < t+radius, rf-(rf-rc)*(z-t)/radius, rc))
        analytic = ((z >= 0)&(z <= h)&(np.hypot(centers[:,0],centers[:,1]) <= r_at)).reshape(grid.n)
        mismatch = float(np.count_nonzero(occ != analytic)/max(int(analytic.sum()),1))
        plate_cells = int(np.sum(np.any(occ, axis=(0,1)) & (grid.axes()[2] <= t) & (grid.axes()[2] >= 0)))
        if mismatch > .05 or plate_cells < 1:
            raise RuntimeError(f"rasterized geometry differs from analytic geometry ({mismatch:g}), plate cells={plate_cells}")
        projected_u = sample_field(u, grid, res["nodes"])
        projected_vm = sample_field(vm, grid, res["nodes"])
        projection = {"voxel_mismatch_fraction":mismatch,"plate_layers":plate_cells,
                      "relative_l2_displacement":float(np.linalg.norm(projected_u-res["u"])/max(np.linalg.norm(res["u"]),1e-30)),
                      "relative_l2_vm":float(np.linalg.norm(projected_vm-res["von_mises"])/max(np.linalg.norm(res["von_mises"]),1e-30)),
                      "interpolation":"linear corner tetrahedral interpolation; C3D10 high-order variation reduced",
                      "qualification":"RESEARCH_ONLY"}
        info = dict(res["info"])
        for evidence in info["native_artifacts"].values():
            evidence["path"] = str(Path(evidence["path"]).resolve().relative_to(out.resolve()))
        limits = job.get("projection_limits")
        if limits:
            failed = {key:projection[key] for key,limit in limits.items() if projection[key]>limit}
            projection["limits"] = limits
            projection["qualification"] = "REJECT" if failed else "REVIEW_REQUIRED"
            if failed:
                return {"tag":tag,"ok":False,"design":res["design"],"native_evidence":info,
                        "load":res["load"],"projection_evidence":projection,
                        "error":f"grid projection tolerance exceeded: {failed}", "seconds":round(time.time()-t0,2)}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(temporary, design=np.array([res["design"][k] for k in job["names"]], np.float32),
                            occupancy=occ.astype(np.uint8), u=u.astype(np.float32), vm=vm.astype(np.float32),
                            nodes=res["nodes"].astype(np.float32), elements=res["elements"].astype(np.int32),
                            u_nodes=res["u"].astype(np.float32), vm_nodes=res["von_mises"].astype(np.float32),
                            names=np.array(job["names"]), reactions=res["reactions"].astype(np.float32))
        os.replace(temporary, path)
        return {"tag": tag, "ok": True, "path": str(path.relative_to(out)),
                "sha256": _sha(path), "native_evidence": info, "projection_evidence": projection,
                "load": res["load"],
                "seconds": round(time.time() - t0, 2),
                "n_nodes": res["info"]["n_nodes"], "n_elements": res["info"]["n_elements"],
                "occupied_cells": int(occ.sum()), "design": res["design"]}
    except Exception as e:                                          # one bad design must not kill the campaign
        return {"tag": tag, "ok": False, "seconds": round(time.time() - t0, 2), "design": job["design"],
                "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_manifest(path, manifest):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(manifest, indent=1, allow_nan=False))
    os.replace(temporary, path)


def _verified_path(out, row):
    path = out / row["path"]
    if path.resolve() != (out / "samples" / f"sample_{row['tag']}.npz").resolve():
        raise ValueError("manifest sample path does not correspond to its tag")
    if not path.is_file() or _sha(path) != row.get("sha256"):
        raise ValueError(f"sample {row['tag']} missing or changed; use a fresh campaign or explicit rerun")
    artifacts = row.get("native_evidence", {}).get("native_artifacts", {})
    if not {"part.geo", "part.inp", "job.inp", "job.frd", "job.log"} <= set(artifacts):
        raise ValueError("missing mandatory native sample evidence")
    for evidence in artifacts.values():
        file = out / evidence["path"]
        if not file.resolve().is_relative_to(out.resolve()) or not file.is_file() or _sha(file) != evidence["sha256"]:
            raise ValueError(f"native sample evidence missing or changed for {row['tag']}")
    return path


def build_campaign(space: DesignSpace, n: int, out: str | Path, *, element_size: float = 0.022,
                   order: int = 1, grid: GridSpec | None = None, parallel: int = 4, seed: int = 0,
                   method: str = "lhs", threads: int = 1, designs: Sequence[dict[str, float]] | None = None,
                   resume: bool = True, projection_limits: dict[str,float] | None = None) -> dict[str, Any]:
    """Build a content-bound native dataset. Reuse only verified samples from the identical campaign contract."""
    out = Path(out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    grid = grid or default_grid(space)
    chosen = list(designs) if designs is not None else space.sample(n, seed=seed, method=method)
    names = list(space.bounds)
    if not chosen:
        raise ValueError("campaign requires at least one design")
    for d in chosen:
        space.validate(d)
    if projection_limits is not None and (
        not projection_limits or set(projection_limits) - {"relative_l2_displacement", "relative_l2_vm"}
        or any(not np.isfinite(v) or v <= 0 for v in projection_limits.values())
    ):
        raise ValueError("projection_limits must specify positive finite relative_l2_displacement and/or relative_l2_vm")
    solver = {"name": "CalculiX ccx", "element": "C3D4" if order == 1 else "C3D10",
              "element_size_m": element_size, "step": "linear static, positive x load",
              "material": {"E_pa": 210e9, "nu": .3, "density_kg_m3": 7850.}}
    contract = {"space": space.as_dict(), "grid": grid.as_dict(), "solver": solver,
                "names": names, "designs": chosen, "sampling": {"method": method, "seed": seed}}
    if projection_limits is not None:
        contract["projection_limits"] = projection_limits
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    path = out / "manifest.json"
    previous = {}
    if resume and path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get("schema") != "pinneapple.usd_structural_surrogate/2" or manifest.get("contract_sha256") != signature:
            raise ValueError("campaign contract changed or legacy manifest; use a fresh directory or resume=False")
        for row in manifest["samples"]:
            if row["ok"]:
                _verified_path(out, row)
                previous[row["tag"]] = row
    elif resume and any((out / "samples").glob("sample_*.npz")):
        raise ValueError("samples exist without a verified campaign manifest; use a fresh directory or resume=False")
    jobs = [{"tag": f"{i:04d}", "design": d, "out": str(out),
             "element_size": element_size, "order": order, "grid": grid.as_dict(),
             "names": names, "threads": threads, "plate_diameter": space.plate_diameter,
             "load_n": space.reference_load, "projection_limits":projection_limits}
            for i, d in enumerate(chosen) if f"{i:04d}" not in previous]
    t0 = time.time()
    results = dict(previous)

    def checkpoint():
        ok = sum(bool(r["ok"]) for r in results.values())
        manifest = {"schema": "pinneapple.usd_structural_surrogate/2", "contract_sha256": signature,
                    "contract": contract, "space": space.as_dict(), "grid": grid.as_dict(), "solver": solver,
                    "reference_load_n": space.reference_load, "n_requested": len(chosen), "n_ok": ok,
                    "n_failed": len(results)-ok, "n_pending": len(chosen)-len(results),
                    "sampling": contract["sampling"], "seconds": round(time.time()-t0,2),
                    "samples": sorted(results.values(), key=lambda r:r["tag"])}
        _atomic_manifest(path, manifest)
        return manifest

    checkpoint()
    if parallel <= 1:
        for job in jobs:
            row = _worker(job)
            results[row["tag"]] = row
            checkpoint()
    else:
        with ProcessPoolExecutor(max_workers=parallel) as ex:
            for future in as_completed([ex.submit(_worker, job) for job in jobs]):
                row = future.result()
                results[row["tag"]] = row
                checkpoint()
    return checkpoint()


class CampaignSamples(dict):
    """Array mapping with the evidence of its verified source campaign."""

    def __init__(self, arrays, evidence):
        super().__init__(arrays)
        self.evidence = evidence


def load_samples(out: str | Path, fields: Sequence[str] = ("design", "occupancy", "u", "vm"),
                 *, require_projection_limits: bool = False) -> dict[str, Any]:
    """Load only the manifest's verified native successes, in recorded order; ignore stale glob matches."""
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("schema") != "pinneapple.usd_structural_surrogate/2":
        raise ValueError("legacy campaign lacks native evidence hashes; rerun with campaign schema /2")
    contract = manifest["contract"]
    signature = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if signature != manifest["contract_sha256"]:
        raise ValueError("campaign contract digest mismatch")
    rows = [r for r in manifest["samples"] if r["ok"]]
    if require_projection_limits:
        limits = contract.get("projection_limits")
        if not limits:
            raise ValueError("declare intended displacement and/or stress projection tolerances before using raster labels")
        for row in rows:
            projection = row.get("projection_evidence", {})
            if any(key not in projection or not np.isfinite(projection[key]) or projection[key]>limit
                   for key,limit in limits.items()):
                raise ValueError("sample did not meet requested raster projection tolerance")
    if not rows or len(rows) != manifest["n_ok"] or len({r["tag"] for r in rows}) != len(rows):
        raise ValueError("no verified successful samples or inconsistent manifest counts")
    per = {f: [] for f in fields}
    for row in rows:
        tag = row["tag"]
        if not tag.isdigit() or int(tag)>=len(contract["designs"]) or row["design"] != contract["designs"][int(tag)]:
            raise ValueError("sample design does not match manifest campaign contract")
        path = _verified_path(out, row)
        with np.load(path, allow_pickle=False) as z:
            design = np.array([row["design"][k] for k in contract["names"]], dtype=np.float32)
            if not np.array_equal(z["design"], design) or z["names"].tolist() != contract["names"]:
                raise ValueError("sample design/name order mismatch")
            for f in fields:
                per[f].append(z[f])
    stacked = {}
    for f, values in per.items():
        try:
            stacked[f] = np.stack(values)
        except ValueError:
            stacked[f] = list(values)
    evidence = {"contract_sha256":manifest["contract_sha256"],
                "projection_limits":contract.get("projection_limits"),
                "projection_rows":[r.get("projection_evidence") for r in rows],
                "accepted_tags":[r["tag"] for r in rows],
                "dataset_sha256": data_digest(stacked) if set(DIGEST_FIELDS)<=set(stacked) else None,
                "mesh_convergence":"NOT_ASSESSED","qualification":"RESEARCH_ONLY"}
    return CampaignSamples(stacked,evidence)


def dataset_card(out: str | Path) -> dict[str, Any]:
    """Audit native reference and raster-label evidence before selecting a surrogate.

    A native balance pass is distinct from solution verification, projection
    accuracy, experimental validation, and application-specific qualification.
    This card does not issue a production approval.
    """
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    # Integrity-check accepted rows without loading their expensive fields.
    if manifest.get("schema") != "pinneapple.usd_structural_surrogate/2":
        raise ValueError("legacy campaign lacks native evidence hashes")
    if manifest["n_ok"]:
        load_samples(out, fields=())
    elif hashlib.sha256(json.dumps(manifest["contract"],sort_keys=True,allow_nan=False).encode()).hexdigest()!=manifest["contract_sha256"]:
        raise ValueError("campaign contract digest mismatch")
    rows = manifest["samples"]
    accepted = [r for r in rows if r["ok"]]
    issues = ["mesh convergence of intended quantities not established for campaign",
              "no independent experimental/application validation",
              "no commercial approval"]
    if not manifest["contract"].get("projection_limits"):
        issues.append("no application-specific raster projection tolerances")
    if manifest.get("n_failed") or manifest.get("n_pending"):
        issues.append("campaign contains failed or pending designs; assess coverage before training")
    return {"schema":"pinneapple.usd_structural.dataset_card/1",
            "status":"REVIEW_REQUIRED" if accepted else "REJECT","research_only":True,
            "contract_sha256":manifest["contract_sha256"],"solver":manifest["solver"],
            "units":{"geometry":"m","displacement":"m","von_mises":"Pa","total_load":"N"},
            "requested":manifest["n_requested"],"native_and_projection_accepted":len(accepted),
            "failed":manifest["n_failed"],"pending":manifest["n_pending"],
            "projection_limits":manifest["contract"].get("projection_limits"),"issues":issues,
            "rows":[{"tag":r["tag"],"ok":r["ok"],"design":r["design"],"load":r.get("load"),
                     "native_evidence":r.get("native_evidence"),"projection_evidence":r.get("projection_evidence"),
                     "sample_sha256":r.get("sha256"),"error":r.get("error")} for r in rows]}
