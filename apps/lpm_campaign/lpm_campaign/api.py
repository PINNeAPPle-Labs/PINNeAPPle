"""LPM Campaign in the Studio: the families, the queue, the refinement rounds and the outside corpora on one screen.

The campaign's own panel (:mod:`benchmarks.lpm_monitor`) already reads the whole thing out of the files a run leaves
behind. This app does not reimplement that reading: it serves the same page, the same ``state.json`` and the same
figures, so the Studio and the terminal cannot drift apart — and it adds the one action the flow needs from a browser,
which is putting the next job in the queue (:mod:`benchmarks.lpm_queue`) without a shell.

    uvicorn lpm_campaign.api:app --port 8137          # from the repository root

Environment:
  LPM_CAMPAIGN_DIR          the campaign directory this app may read, and whose queue it may extend
                            (default ``~/lpm-campaign``)
  LPM_USER / LPM_PASSWORD   HTTP Basic login on everything except /health (see apps/_shared/README.md)

What it deliberately does not do: start a job. The queue is run by ``python -m benchmarks.lpm_queue``, which holds the
lock, waits for the campaign to finish and writes the record; an app that started jobs from a request would be a
second runner competing with the first for the same directory. Enqueuing is the action here, running is the runner's.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]                                   # the checkout this app lives in
sys.path.insert(0, str(ROOT))                            # ``benchmarks`` is the campaign's own code
sys.path.append(str(HERE.parents[2] / "_shared"))        # appkit
from appkit import install  # noqa: E402

from benchmarks import lpm_monitor, lpm_queue  # noqa: E402

VERSION = "1.0.0"
#: the one directory this app reads, and the only one whose queue it will extend
CAMPAIGNS = Path(os.environ.get("LPM_CAMPAIGN_DIR") or Path.home() / "lpm-campaign").expanduser()

app = FastAPI(
    title="LPM Campaign", version=VERSION,
    description="Large Physics Model campaign: one design space per family with its held-out error against the "
                "constant field, the queue of jobs that runs them one at a time, the refinement rounds (stage 1) and "
                "the outside corpora the models were scored on. GET /state.json is the whole thing; POST /api/queue "
                "adds the next job.")
app.add_middleware(GZipMiddleware, minimum_size=2000)
install(app, prefix="LPM")


def _root(value: str | None = None) -> Path:
    """The campaign directory, confined to ``LPM_CAMPAIGN_DIR``.

    The app reads paths that arrive in a query string, so the only ones it accepts are the configured root and
    directories below it: a dashboard that could be asked for ``/etc`` would make every file on the machine readable
    through a URL.
    """
    base = CAMPAIGNS.resolve()
    if not value:
        return base
    target = Path(value).expanduser().resolve()
    if target != base and base not in target.parents:
        raise HTTPException(status_code=400, detail=f"{target} is outside the campaign directory ({base})")
    return target


def _campaign(out: str | None) -> Path:
    root = _root(out)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"{root} is not a campaign directory")
    return root


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": VERSION, "root": str(CAMPAIGNS), "exists": CAMPAIGNS.is_dir()}


@app.get("/state.json")
def state(out: str | None = None) -> JSONResponse:
    """The whole campaign as the files describe it — the same document the local panel polls."""
    return JSONResponse(lpm_monitor.state(_campaign(out)))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """The panel's page: it polls ``state.json`` next to it, which this app serves."""
    return HTMLResponse(lpm_monitor.page())


@app.get("/figure/{family}/{name}")
def figure(family: str, name: str, out: str | None = None) -> Response:
    """One figure of one family, out of the campaign's own ``model/figures`` — and never outside it."""
    root = _campaign(out)
    if any("/" in part or part.startswith(".") for part in (family, name)):
        raise HTTPException(status_code=400, detail="a figure is one file of one family")
    path = (root / family / "model" / "figures" / name).resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail=f"{family}/model/figures/{name} is not there")
    return FileResponse(path)


class Job(BaseModel):
    """One queued job: what to run, where, and after what."""

    title: str = Field(..., min_length=3, description="what a person reads in the queue")
    command: list[str] = Field(..., min_length=1, description="an argument vector, never a shell string")
    cwd: str | None = Field(None, description="where to run it (default: the campaign directory)")
    depends_on: list[str] = Field(default_factory=list, description="jobs that must finish first")
    id: str | None = Field(None, description="a name for the job (default: studio-NN)")


@app.post("/api/queue")
def enqueue(job: Job, out: str | None = None) -> dict[str, Any]:
    """Add a job to the queue. It runs when the runner reaches it, not when this returns."""
    root = _campaign(out)
    path = root / "queue" / "queue.json"
    document = lpm_queue.load(path) if path.is_file() else {"schema": lpm_queue.QUEUE_SCHEMA, "jobs": []}
    known = {entry.get("id") for entry in document["jobs"]}
    job_id = job.id or f"studio-{len(document['jobs']) + 1:02d}"
    if job_id in known:
        raise HTTPException(status_code=409, detail=f"a job {job_id!r} is already in the queue")
    missing = [dep for dep in job.depends_on if dep not in known]
    if missing:
        raise HTTPException(status_code=400, detail=f"depends on {missing}, which is not in the queue")
    document["jobs"].append({"id": job_id, "title": job.title, "cwd": job.cwd or str(root),
                             "command": [str(part) for part in job.command], "depends_on": job.depends_on,
                             "status": "pending"})
    lpm_queue.save(path, document)
    return {"id": job_id, "queued": len(document["jobs"]), "path": str(path)}


@app.get("/api/family/{name}")
def family(name: str, out: str | None = None) -> dict[str, Any]:
    """One family in full: the card it was measured into, the round that refined it, and its figures."""
    root = _campaign(out)
    if "/" in name or name.startswith("."):
        raise HTTPException(status_code=400, detail="a family is a directory name")
    card = root / name / "model" / "card.json"
    if not card.is_file():
        raise HTTPException(status_code=404, detail=f"{name} has no card: it has not been fitted")
    figures_dir = root / name / "model" / "figures"
    refinement = root / name / "model" / "refinement.json"
    return {"name": name, "card": json.loads(card.read_text(encoding="utf-8")),
            "refinement": json.loads(refinement.read_text(encoding="utf-8")) if refinement.is_file() else None,
            "figures": sorted(p.name for p in figures_dir.glob("*")) if figures_dir.is_dir() else []}
