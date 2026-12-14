"""The local reference campaign: the shared Ahmed simulator, run again on this machine, with the volume kept.

The committed study in ``examples/end_to_end/ahmed_body`` solved 84 designs on a remote machine and kept the
coefficients, the skin fields and the flow scenes. That is the reference this example inherits, but it is not enough
for a decision about 3-D fields: the volume was written only for the baseline. So the designs are run again here, on
the same simulator with the same mesh and the same iteration count, and the volume is sampled on the lattice before
the case is deleted.

Two things come out of it: the volume fields the models learn from, and a measurement of how far the reference is
from being reproducible at all -- same code, different machine -- which is itself a number the trust decision needs.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

import numpy as np

from . import config, volume

__all__ = ["designs", "committed_doe_plan", "run_one", "run_campaign", "load_cases", "records"]

DOE_PLAN = os.path.join(config.REPO, "examples", "end_to_end", "ahmed_body", "results", "doe_plan.json")


def committed_doe_plan() -> list[dict[str, float]]:
    with open(DOE_PLAN) as f:
        return json.load(f)["cases"]


def _unit(row: dict[str, float], space: dict[str, list[float]]) -> np.ndarray:
    return np.array([(row[k] - space[k][0]) / (space[k][1] - space[k][0]) for k in ("slant_deg", "clearance", "speed")])


def designs() -> list[dict[str, Any]]:
    """The local campaign: a maximin subset of the committed plan, the measured slant sweep, and the baseline probe.

    Deterministic: the first pick is the plan point nearest the centre of the design cube, and every next pick is the
    one furthest from the chosen set (greedy maximin), so the subset is a function of the committed plan alone.
    """
    cfg = config.load()
    space = {k: v for k, v in cfg["design_space"].items() if k != "baseline"}
    plan = committed_doe_plan()
    U = {p["id"]: _unit(p, space) for p in plan}
    n = int(cfg["campaign"]["n_doe"])
    centre = np.array([0.5, 0.5, 0.5])
    first = min(U, key=lambda k: float(np.linalg.norm(U[k] - centre)))
    chosen = [first]
    while len(chosen) < n:
        best = max((k for k in U if k not in chosen),
                   key=lambda k: min(float(np.linalg.norm(U[k] - U[c])) for c in chosen))
        chosen.append(best)
    by_id = {p["id"]: p for p in plan}
    out = [{"id": by_id[k]["id"], "purpose": "doe", **{kk: float(by_id[k][kk]) for kk in space}} for k in chosen]
    for s in cfg["campaign"]["validation_slants_deg"]:
        out.append({"id": f"val_{s:04.1f}", "purpose": "validation", "slant_deg": float(s),
                    "clearance": float(cfg["campaign"]["validation_clearance"]),
                    "speed": float(cfg["campaign"]["validation_speed"])})
    out.append({"id": "baseline", "purpose": "baseline", **{k: float(v) for k, v in cfg["design_space"]["baseline"].items()}})
    # designs added after the first domain assessment, to close a measured gap in the evidence around the query design
    for r in cfg["campaign"].get("reinforce", []):
        out.append({"purpose": "reinforce", **{k: float(r[k]) for k in space}, "id": str(r["id"])})
    return out


# ── one design ──────────────────────────────────────────────────────────────────────────────────────────────
def run_one(case: dict[str, Any], folder: str | None = None, keep: bool = False) -> dict[str, Any]:
    """Run one design, sample its volume and skin, write the record. Skipped when the record already exists.

    ``keep`` leaves the OpenFOAM case on disk after sampling, so the case itself can be inspected (the physics
    linter runs on the case, not on the sampled lattice).
    """
    from pinneapple_autolab.domains import ahmed as A
    from pinneapple_autolab.ledger import RunRecord, environment

    folder = folder or config.RUNS
    rid = str(case["id"])
    rec_path = os.path.join(folder, "results", f"{rid}.json")
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            return json.load(f)
    params = {k: float(v) for k, v in case.items() if k not in ("id", "purpose")}
    cfg = config.load()["campaign"]
    case_dir = os.path.join(folder, "cases", rid)
    os.makedirs(os.path.dirname(rec_path), exist_ok=True)
    if not os.path.exists(os.path.join(folder, "environment.json")):
        with open(os.path.join(folder, "environment.json"), "w") as f:
            json.dump(environment(), f, indent=1, default=str)
    sim = A.AhmedAero(mesh=cfg["mesh"], iterations=int(cfg["iterations"]), procs=int(cfg["procs"]), keep_cases=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = sim.run(params, case_dir)
    meta = dict(out.meta)
    if out.ok:
        vol = volume.sample_case(case_dir)
        wall = volume.wall_samples(case_dir, params)
        payload = {**vol, **{k: wall[k] for k in ("xyz", "cp", "cf", "yplus", "template_points", "template_cp",
                                                  "template_cf", "surface_points", "surface_faces",
                                                  "surface_cp", "surface_cf", "regions")}}
        fields_path = os.path.join(folder, "fields", f"{rid}.npz")
        volume.save_volume(fields_path, payload, meta={"params": params, "case": rid, "purpose": case.get("purpose")})
        meta["volume"] = {"points": int(len(vol["U"])), "inside": int(vol["inside"].sum()),
                          "cells": int(vol["cells"][0])}
    else:
        fields_path = ""
    rec = RunRecord(rid, str(case.get("purpose", "doe")), params, bool(out.ok), dict(out.outputs), out.message,
                    float(out.cost_s), started, "", {}, _jsonable(meta), fields_path)
    with open(rec_path + ".tmp", "w") as f:
        json.dump(rec.to_dict(), f, indent=1)
    os.replace(rec_path + ".tmp", rec_path)
    if out.ok and not keep:        # a failed case is kept: its logs are the only evidence of what went wrong
        shutil.rmtree(case_dir, ignore_errors=True)
    return rec.to_dict()


def _jsonable(d: Any) -> Any:
    if isinstance(d, dict):
        return {str(k): _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, (np.floating, np.integer)):
        return float(d)
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (str, int, float, bool)) or d is None:
        return d
    return str(d)


def run_campaign(workers: int | None = None, only: str | None = None, folder: str | None = None) -> list[dict[str, Any]]:
    """Every design in parallel workers (each worker runs OpenFOAM on its own ``procs`` ranks)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    folder = folder or config.RUNS
    cfg = config.load()["campaign"]
    cases = designs()
    if only:
        cases = [c for c in cases if c.get("purpose") == only]
    todo = [c for c in cases if not os.path.exists(os.path.join(folder, "results", f"{c['id']}.json"))]
    print(f"{len(cases) - len(todo)} of {len(cases)} designs already on disk; running {len(todo)}")
    done: list[dict[str, Any]] = []
    if not todo:
        return records(folder)
    with ProcessPoolExecutor(max_workers=int(workers or cfg["workers"])) as ex:
        futures = {ex.submit(run_one, c, folder): c["id"] for c in todo}
        for fut in as_completed(futures):
            rid = futures[fut]
            try:
                rec = fut.result()
                print(f"[{rid}] {'ok' if rec['ok'] else 'FAILED'} CD={rec['outputs'].get('CD', float('nan')):.4f} "
                      f"({rec.get('cost_s', 0):.0f} s)", flush=True)
                done.append(rec)
            except Exception as exc:  # noqa: BLE001 - one design failing must not kill the campaign
                print(f"[{rid}] raised {type(exc).__name__}: {exc}", flush=True)
    return records(folder)


def records(folder: str | None = None) -> list[dict[str, Any]]:
    from pinneapple_autolab.ledger import RunRecord

    folder = folder or config.RUNS
    d = os.path.join(folder, "results")
    if not os.path.isdir(d):
        return []
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                out.append(RunRecord(**json.load(fh)))
    return out


def load_cases(folder: str | None = None, ids: list[str] | None = None) -> dict[str, Any]:
    """``{id: {params, outputs, meta, U, p, inside, cp, ...}}`` for the designs that finished."""
    folder = folder or config.RUNS
    out = {}
    for rec in records(folder):
        if not rec.ok or (ids is not None and rec.id not in ids):
            continue
        path = rec.fields_path or os.path.join(folder, "fields", f"{rec.id}.npz")
        if not os.path.exists(path):
            continue
        vol = volume.load_volume(path)
        out[rec.id] = {"params": rec.params, "outputs": rec.outputs, "meta": rec.meta, "purpose": rec.purpose,
                       **{k: vol[k] for k in ("U", "p", "inside")},
                       **{k: vol[k] for k in ("template_points", "template_cp", "surface_points", "surface_faces",
                                              "surface_cp", "regions") if k in vol}}
    return out
