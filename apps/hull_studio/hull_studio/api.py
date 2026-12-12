"""Hull Studio: the conversation that builds a ship-resistance case, the run, and the page that comes back.

The chat is :mod:`hull_studio.chat` (a deterministic reader of numbers and keywords in Portuguese and English, one
question at a time). The run is the library: ``ShipResistance`` (interFoam, VOF free surface) and/or
``ShipDoubleBody`` (steady RANS on the hull mirrored at the waterline), read back into the report of
:func:`pinneapple_autolab.domains.ship_report.render_dashboard` -- figures, the 3-D scene and the VeriPhysics parecer.

``HULLSTUDIO_REPLAY`` points the app at a folder produced by
``examples/end_to_end/hull_resistance/02_studio_pipeline.py``: the app then shows that recorded run instead of solving,
which is how the interface can be demonstrated without a towing tank's worth of CPU. Anything it shows in that mode is
labelled as replayed.

Run:  uvicorn hull_studio.api:app --port 8155      (from apps/hull_studio)

Environment (the rest is in apps/_shared/README.md):
  HULLSTUDIO_USER / HULLSTUDIO_PASSWORD(_HASH)   login on everything except /health
  HULLSTUDIO_FREE_RUNS                           free runs per caller and month (default 10)
  HULLSTUDIO_MAX_JOBS                            concurrent runs (default 1: a run owns the cores)
  HULLSTUDIO_LIVE=1                              allow solving (default: only the replay folder, if any)
  HULLSTUDIO_REPLAY                              folder of a recorded pipeline run to show
  HULLSTUDIO_PROCS                               cores per run (default 8)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "_shared"))
from appkit import install, install_runtime  # noqa: E402

from .chat import Session, estimate_minutes, plan_text, reply  # noqa: E402

VERSION = "1.0.0"
LIVE = os.environ.get("HULLSTUDIO_LIVE") == "1"
REPLAY = os.environ.get("HULLSTUDIO_REPLAY") or ""
PROCS = int(os.environ.get("HULLSTUDIO_PROCS") or 8)
HERE = Path(__file__).resolve().parent

app = FastAPI(title="PINNeAPPle Hull Studio", version=VERSION,
              description="A ship-resistance case built in conversation, solved, and reported with its parecer.")
install(app, prefix="HULLSTUDIO")
rt = install_runtime(app, prefix="HULLSTUDIO", name="hull_studio", units={"runs": 10}, max_jobs=1,
                     job_max_seconds=6 * 3600)
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
app.mount("/runs", StaticFiles(directory=str(rt.root / "jobs"), check_dir=False), name="runs")   # job output


# ---------------------------------------------------------------------- the conversation
class Turn(BaseModel):
    messages: list[dict[str, str]] = Field(default_factory=list, max_length=200)


@app.post("/v1/chat")
def chat(turn: Turn):
    """Read the whole transcript (the client keeps it), answer the last message, and return the slots so far.

    Stateless on purpose: the transcript *is* the session, so a reload, a second tab or a retry cannot disagree with
    what the person was told."""
    s = Session()
    out: dict[str, Any] = {"reply": "", "slots": {}, "missing": list(s.missing), "ready": False, "plan": ""}
    for m in turn.messages:
        if m.get("role") != "user":
            continue
        out = reply(s, str(m.get("content", "")))
    if not turn.messages or turn.messages[-1].get("role") != "user":
        out = {"reply": "Tell me the hull and the speed, and I will build the case.",
               "slots": s.slots, "missing": list(s.missing), "ready": False, "plan": ""}
    out["estimate_minutes"] = estimate_minutes(s.slots) if s.ready else {}
    out["mode"] = "live" if LIVE else ("replay" if REPLAY else "unavailable")
    return out


@app.get("/api/meta")
def meta():
    from pinneapple_autolab.domains.ship import DOUBLE_BODY_MESHES, MESHES, VARIABLES

    return {"version": VERSION, "live": LIVE, "replay": bool(REPLAY), "procs": PROCS,
            "variables": [{"name": v.name, "lower": v.lower, "upper": v.upper, "unit": v.unit} for v in VARIABLES],
            "meshes": {"reference": sorted(MESHES), "screening": sorted(DOUBLE_BODY_MESHES)},
            "routes": ["both", "reference", "screening"], "levels": ["quick", "standard"],
            "what_it_is": ("A resistance case built in conversation: geometry, then the VOF reference route and/or the "
                           "double-body screening route, then the fields, the 3-D view and the verification parecer. "
                           "It does not replace CFD -- it runs it, and says what the result is worth.")}


# ---------------------------------------------------------------------- the run
class RunRequest(BaseModel):
    slots: dict[str, Any]
    mode: str | None = None


@app.post("/v1/run")
def run(request: Request, req: RunRequest):
    s = Session(slots={k: v for k, v in req.slots.items()})
    if not s.ready:
        raise HTTPException(422, f"the case is not complete: missing {s.missing}")
    mode = req.mode or ("live" if LIVE else ("replay" if REPLAY else ""))
    if mode == "replay" and not REPLAY:
        raise HTTPException(409, "this install has no recorded run to replay; set HULLSTUDIO_REPLAY or HULLSTUDIO_LIVE=1")
    if mode == "live" and not LIVE:
        raise HTTPException(409, "solving is off on this install; set HULLSTUDIO_LIVE=1 to run the cases here")
    return rt.submit(request, "pipeline", {"slots": s.slots, "mode": mode, "procs": PROCS}, units={"runs": 1})


def pipeline_job(params: dict, ctx) -> dict:
    """Replay a recorded run, or solve the case and build the page. The mode is in the job, not in the install."""
    if params["mode"] == "replay":
        return _replay(ctx)
    return _solve(params, ctx)


rt.jobs.register("pipeline", pipeline_job)


def _replay(ctx) -> dict:
    src = Path(REPLAY)
    if not (src / "dashboard.html").exists():
        raise FileNotFoundError(f"no dashboard.html in {src}: point HULLSTUDIO_REPLAY at a recorded pipeline run")
    out = ctx.workdir
    out.mkdir(parents=True, exist_ok=True)
    ctx.progress(0.2, "copying the recorded run")
    for item in ("dashboard.html", "veriphysics.html", "pipeline.json"):
        if (src / item).exists():
            shutil.copy(src / item, out / item)
    if (src / "scene").is_dir():
        shutil.copytree(src / "scene", out / "scene", dirs_exist_ok=True)
    for f in src.glob("*.png"):
        shutil.copy(f, out / f.name)
    ctx.progress(1.0, "replayed")
    info = json.loads((src / "pipeline.json").read_text()) if (src / "pipeline.json").exists() else {}
    return {"mode": "replay", "status": info.get("status", "unknown"), "reason": info.get("reason", ""),
            "dashboard": "/runs/" + ctx.job_id + "/dashboard.html",
            "dossier": "/runs/" + ctx.job_id + "/veriphysics.html" if (src / "veriphysics.html").exists() else "",
            "scene": "/runs/" + ctx.job_id + "/scene/scene.html" if (src / "scene" / "scene.html").exists() else "",
            "reference": info.get("reference", {}), "steps": info.get("steps", []),
            "note": "this is a recorded run, replayed; nothing was solved on this machine now"}


def _solve(params: dict, ctx) -> dict:
    """Solve the case the conversation built, then read it back into the same page a recorded run produces."""
    from pinneapple_autolab.domains.ship import MESHES as REF_MESHES
    from pinneapple_autolab.domains.ship import VARIABLES
    from pinneapple_autolab.domains.ship_report import plan_screening_doe, render_dashboard
    from pinneapple_autolab.domains.ship_verdict import parecer_of_run
    from pinneapple_simulation.naval.ship_double_body import ShipDoubleBody
    from pinneapple_simulation.naval.ship_resistance import ShipResistance

    s = Session(slots=dict(params["slots"]))
    hull, speed = s.design()
    procs = int(params.get("procs") or PROCS)
    out = ctx.workdir
    out.mkdir(parents=True, exist_ok=True)
    steps: list[dict] = []
    ref = None
    t0 = time.perf_counter()
    if s.slots["route"] in ("both", "reference"):
        mesh = {"quick": "L0", "standard": "campaign"}[s.slots["level"]]
        assert mesh in REF_MESHES
        ctx.progress(0.1, f"interFoam on mesh {mesh}: meshing and solving (this is the hours-long path)")
        sim = ShipResistance(hull=hull, speed=speed, mesh=mesh, procs=procs, end_time=30.0, sample_every=1.0)
        meta = sim.run(str(out / "reference-case"), procs, log=lambda m: ctx.progress(0.1, m))
        if not meta.get("ok"):
            raise RuntimeError(f"the reference case did not finish: {meta.get('error')}")
        steps.append({"name": "reference CFD", "text": f"interFoam on mesh {mesh}", "seconds": meta.get("seconds", 0)})
        ref = meta
    if s.slots["route"] in ("both", "screening"):
        ctx.progress(0.7, "simpleFoam on the double-body case")
        mesh = {"quick": "L0", "standard": "L1"}[s.slots["level"]]
        run = ShipDoubleBody(hull, speed=speed, mesh=mesh, procs=procs)
        db = run.run(str(out / "screening-case"), procs, log=lambda m: ctx.progress(0.7, m))
        steps.append({"name": "screening CFD", "text": f"simpleFoam on the double body, mesh {mesh}",
                      "seconds": db.get("seconds", 0)})
        if ref is None:                                # no free surface: the page says so and shows the double body
            ref = _double_body_as_reference(db, hull, speed)
    if ref is None:
        raise RuntimeError("the case asked for no route")
    ctx.progress(0.85, "the parecer and the page")
    meta = dict(ref)
    meta.update(speed=speed, mesh="", procs=procs, end_time=float(ref.get("t_last", 0.0)),
                cases=str(out), hull=hull.__dict__)
    parecer = parecer_of_run({v.name: float(s.slots[v.name]) for v in VARIABLES}, meta, actor="hull studio",
                             out_html=str(out / "veriphysics.html"))
    render_dashboard(hull, speed, ref, out_dir=str(out), parecer=parecer, doe=plan_screening_doe(8), steps=steps,
                     run_name=str(out), title=f"Hull resistance, L {hull.L:g} m, Fr {s.slots['Fr']:g}")
    ctx.progress(1.0, parecer["status"])
    return {"mode": "live", "status": parecer["status"], "reason": parecer.get("reason", ""),
            "dashboard": "/runs/" + ctx.job_id + "/dashboard.html", "dossier": "/runs/" + ctx.job_id + "/veriphysics.html",
            "scene": "/runs/" + ctx.job_id + "/scene/scene.html", "seconds": round(time.perf_counter() - t0, 1),
            "steps": steps, "note": "solved on this machine now; the resistances are in the page"}


def _double_body_as_reference(out: dict, hull, speed: float) -> dict:
    """The read-back a page needs, from a double-body run: no history of a free surface, no wave."""
    import numpy as np

    from pinneapple_autolab.domains.ship import on_template, wave_grid
    from pinneapple_simulation.naval.ship_resistance import hull_template

    r = out["resistance"]
    surface = out["result"].surface
    cp = on_template(hull, surface, "cp")
    cf = on_template(hull, surface, "cf")
    V, _, _ = hull_template(hull)
    wx, wy = wave_grid()
    return {"Rt": r["Rt_N"], "Ct": r["Ct"], "R_pressure": r["Rp_N"], "R_viscous": r["Rv_N"], "Cf": r["Cf_field"],
            "Cf_ittc57": r["Cf_ittc57"], "wetted_area": r["wetted_area"], "cells": r["cells"],
            "hull_points": V, "hull_cp": cp, "hull_cf": cf, "wave": np.zeros(wx.size),
            "wave_x": wx, "wave_y": wy, "wave_amplitude": 0.0, "t_last": 0.0,
            "history": [{"t": 0.0, **{k: r[k] for k in ("Rt_N", "Rp_N", "Rv_N")}}],
            "Rt_settled": float("nan"), "route": "double body: no free surface, so no wave resistance"}


@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "live": LIVE, "replay": bool(REPLAY)}


@app.get("/")
def index():
    return FileResponse(str(HERE / "static" / "index.html"))


@app.exception_handler(Exception)
def _boom(request: Request, exc: Exception):  # pragma: no cover - the generic path the security layer also handles
    return JSONResponse({"detail": type(exc).__name__}, status_code=500)


__all__ = ["app", "pipeline_job", "chat", "meta", "run", "Session", "plan_text"]
