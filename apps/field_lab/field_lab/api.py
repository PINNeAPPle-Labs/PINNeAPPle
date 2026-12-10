"""Field Surrogate Lab: a folder of simulations in, a trained surrogate measured on unseen geometries and checked by
the VeriPhysics gates out — from the browser.

The screen behind ``pinneapple_arena.fieldbench``. Point it at a folder that carries a ``dataset.json`` (the open
dataset description), read the description and run the experiment: several architectures under one wall-clock budget,
scored on the test cases the models never saw, then verified by the gates on the prediction the run saved.

Glue only: the run is ``pinneapple_arena.fieldbench.run_experiment`` and the gates are
``pinneapple_veriphysics.surrogate_gates``. A run takes minutes on a CPU, so it happens in a background thread and the
page polls ``GET /api/status``; ``POST /api/run`` starts one (409 while one is running).

Run:  uvicorn field_lab.api:app --port 8186   (from apps/field_lab)

Environment (all optional): FLAB_USER / FLAB_PASSWORD_HASH (or FLAB_PASSWORD) for an HTTP Basic login on everything
except /health; FLAB_DATA_DIR where runs are written (default: this app's ``_out/``); FLAB_EPOCHS and FLAB_BUDGET_S for
the budget the page offers; the rest (rate limits, body size, audit trail) in apps/_shared/README.md.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "_shared"))
from appkit import install  # noqa: E402

VERSION = "1.0.0"
STATIC = Path(__file__).resolve().parent / "static"
OUT = Path(os.environ.get("FLAB_DATA_DIR") or (Path(__file__).resolve().parents[1] / "_out")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

DEFAULT_EPOCHS = int(os.environ.get("FLAB_EPOCHS") or 40)
DEFAULT_BUDGET_S = float(os.environ.get("FLAB_BUDGET_S") or 90.0)
DEFAULT_ARCHITECTURES = ["transolver", "geotransolver"]

_idle: dict[str, Any] = {"status": "idle", "stage": "", "progress": 0.0, "result": None, "error": None,
                         "started_at": None, "finished_at": None, "dataset": None}
_state: dict[str, Any] = {"run": dict(_idle)}
_lock = threading.Lock()


class RunRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1024,
                      description="the folder (or the dataset.json) to run, on this machine")
    architectures: list[str] = Field(default_factory=lambda: list(DEFAULT_ARCHITECTURES), min_length=1)
    epochs: int = Field(default=DEFAULT_EPOCHS, ge=1, le=2000)
    seeds: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=8)
    budget_seconds: float = Field(default=DEFAULT_BUDGET_S, gt=0, le=86400)
    tolerance: float = Field(default=0.05, gt=0, le=1, description="the accuracy gate, as a fraction")
    max_nodes: int = Field(default=1200, ge=64, le=200_000)


def _dataset_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_dir():
        path = path / "dataset.json"
    if not path.is_file():
        raise HTTPException(400, f"{path} does not exist")
    return path


def _summary(path: Path) -> dict[str, Any]:
    """What an uploaded description says, without the data files it names (they are not here yet)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [c for c in (raw.get("cases") or []) if isinstance(c, dict)]
    return {"path": str(path), "name": raw.get("name"), "format": raw.get("format") or "npz",
            "fields": list((raw.get("fields") or {}).keys()), "design": list(raw.get("design") or ()),
            "n_cases": len(cases),
            "geometries": len({str(c.get("geometry_id") or c.get("id")) for c in cases}),
            "splits": {k: len(v or []) for k, v in (raw.get("splits") or {}).items()}}


def _run(request: RunRequest) -> None:
    from pinneapple_arena.fieldbench import ExperimentSettings, OpenDatasetSpec, run_experiment
    from pinneapple_arena.fieldbench.protocol import subsample_nodes

    run = _state["run"]
    try:
        run.update(stage="reading the description", progress=0.05)
        spec = OpenDatasetSpec.load(_dataset_path(request.path))
        run["dataset"] = spec.manifest()
        settings = ExperimentSettings(epochs=request.epochs, seeds=tuple(request.seeds),
                                      budget_seconds=request.budget_seconds, n_boot=400,
                                      max_nodes=request.max_nodes)
        # the spec goes to the run, not a dataset built here: that is what keeps the manifest (fields, units, design,
        # fingerprint) in the report. The reference for the gates is rebuilt the same way and subsampled with the same
        # seed, so the nodes are the ones the run trained and scored on.
        run.update(stage="reading the cases", progress=0.12)
        reference = spec.build()
        if request.max_nodes:
            reference = subsample_nodes(reference, int(request.max_nodes))
        run.update(stage="training", progress=0.2)
        result = run_experiment(spec, architectures=request.architectures, settings=settings,
                                out_dir=OUT / f"run-{time.strftime('%Y%m%d-%H%M%S')}", save_predictions=True)
        run.update(stage="verifying", progress=0.92)
        verification = _verification(spec, reference, result, tolerance=request.tolerance)
        run.update(status="done", stage="finished", progress=1.0,
                   result={"rows": result["rows"], "trials": _without_arrays(result["trials"]),
                           "table": result["table"], "paths": result["paths"], "seconds": result["seconds"],
                           "dataset": result["dataset"], "settings": result["settings"],
                           "verification": verification})
    except Exception as exc:                                   # noqa: BLE001 -- it is shown on the page
        run.update(status="error", stage="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        run["finished_at"] = time.time()


def _without_arrays(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trials minus the per-case vectors the page does not draw."""
    keep = ("architecture", "source", "family", "seed", "status", "error", "rel_l2", "r2", "mae", "rmse", "ci95",
            "params_m", "train_seconds", "epochs_run", "budget_hit", "latency_ms", "pred_spread", "stalled")
    return [{k: t.get(k) for k in keep if k in t} for t in trials]


def _verification(spec: Any, reference_dataset: Any, result: dict, *, tolerance: float) -> dict:
    """The accuracy gate of VeriPhysics on the best row's saved prediction, one gate per output field.

    A gate that cannot be asked is reported as ``passed: None`` — never as passed; that is the package's rule."""
    import numpy as np

    from pinneapple_data.schema.bundle import PhysicsDataBundle
    from pinneapple_data.schema.models import Field
    from pinneapple_veriphysics.surrogate_gates import run_surrogate_gates

    names = [str(name) for name in spec.fields]
    best = next((row for row in result["rows"] if row.get("rel_l2_mean") is not None), None)
    if best is None:
        return {"verdict": "NOT ASSESSED", "reason": "no architecture finished training", "gates": []}
    stored = result["paths"].get("predictions")
    if not stored:
        return {"verdict": "NOT ASSESSED", "reason": "the experiment saved no predictions",
                "model": best["architecture"], "gates": []}
    cases = [str(c) for c in reference_dataset.splits["test"]]
    saved = np.load(stored)
    missing = [i for i in range(len(cases)) if f"{best['architecture']}__{i}" not in saved]
    if missing:
        return {"verdict": "NOT ASSESSED", "model": best["architecture"],
                "reason": f"predictions missing for test cases {missing}", "gates": []}
    predicted = np.concatenate([np.asarray(saved[f"{best['architecture']}__{i}"]).reshape(-1, len(names))
                                for i in range(len(cases))], axis=0)
    reference = np.concatenate([np.asarray(reference_dataset[c].target()).reshape(-1, len(names))
                               for c in cases], axis=0)
    if predicted.shape != reference.shape:
        return {"verdict": "NOT ASSESSED", "model": best["architecture"],
                "reason": f"the prediction has shape {predicted.shape}, the reference {reference.shape} — the gate "
                          "does not compare two different point sets", "gates": []}
    gates, failed, unasked = [], False, False
    for k, name in enumerate(names):
        unit = spec.units.get(name, "1")
        column = predicted[:, k].astype(np.float64)
        field = Field.from_array(name, column, unit=unit)
        bundle = PhysicsDataBundle.from_arrays({field.data.key: column}, fields=[field], source="trained model")
        report = run_surrogate_gates(bundle, reference=reference[:, k].astype(np.float64), field=name,
                                     model=str(best["architecture"]), tolerance=tolerance, gates=("accuracy",))
        for gate in report.results:
            failed |= gate.passed is False
            unasked |= gate.passed is None
            gates.append({"field": name, "unit": unit, "gate": gate.check_id, "passed": gate.passed,
                          "value": gate.value, "tolerance": gate.tolerance, "detail": gate.detail})
    return {"verdict": "FAILED" if failed else "NOT ASSESSED" if unasked else "APPROVED",
            "model": best["architecture"], "tolerance": tolerance, "cases": cases, "gates": gates}


app = FastAPI(title="Field Surrogate Lab", version=VERSION,
              description="A folder of simulations in, a trained surrogate measured on the geometries it never saw and "
                          "checked by the VeriPhysics gates out.")
app.add_middleware(GZipMiddleware, minimum_size=2000)
install(app, prefix="FLAB")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": VERSION}


@app.get("/api/meta")
def meta() -> dict:
    from pinneapple_arena.fieldbench import catalog_architectures
    from pinneapple_arena.fieldbench.presets import open_datasets

    return {"architectures": catalog_architectures(),
            "defaults": {"architectures": DEFAULT_ARCHITECTURES, "epochs": DEFAULT_EPOCHS,
                         "budget_seconds": DEFAULT_BUDGET_S},
            "fluidsbench": [{"dataset_id": p.dataset_id, "name": p.name, "status": p.status, "domain": p.domain,
                             "metric_note": p.metric_note} for p in open_datasets()],
            "data_dir": str(OUT), "format": "pinneapple-open-dataset-v1"}


@app.post("/api/validate")
async def validate(file: UploadFile | None = None, path: str = "") -> dict:
    """Read a description before running it: the manifest, or every problem one per line.

    A ``dataset.json`` sent on its own is checked as a description — its cases name files that live next to it, so
    those come back as *missing files*, which is what a description being written, or sent ahead of its data, looks
    like. Give ``path`` for a folder already on this machine to have the files checked too."""
    from pinneapple_arena.fieldbench import OpenDatasetError, OpenDatasetSpec

    if file is not None:
        raw = await file.read()
        target = OUT / "uploaded"
        target.mkdir(parents=True, exist_ok=True)
        source = target / "dataset.json"
        source.write_bytes(raw)
        try:
            json.loads(raw.decode("utf-8"))
        except Exception as exc:                           # noqa: BLE001 -- the message is the answer
            return {"ok": False, "problems": [f"dataset.json: {type(exc).__name__}: {exc}"], "missing_files": []}
    else:
        if not path:
            raise HTTPException(400, "send a dataset.json, or give the path to a folder on this machine")
        source = _dataset_path(path)
    try:
        spec = OpenDatasetSpec.load(source)
    except OpenDatasetError as exc:
        lines = [ln.strip() for ln in str(exc).splitlines()[1:] if ln.strip()]   # line 0 is the file name
        missing = [ln for ln in lines if "does not exist next to" in ln]
        problems = [ln for ln in lines if "does not exist next to" not in ln]
        if problems:
            return {"ok": False, "problems": problems, "missing_files": missing}
        try:
            summary = _summary(source)
        except Exception:                                  # noqa: BLE001 -- not JSON we can summarise
            summary = {"path": str(source)}
        return {"ok": True, "manifest": None, "summary": summary, "problems": [], "missing_files": missing,
                "note": "the description is sound; those files have to be next to it before a run"}
    return {"ok": True, "manifest": spec.manifest(), "problems": [], "missing_files": []}


@app.post("/api/run", status_code=202)
def run(request: RunRequest) -> dict:
    from pinneapple_arena.fieldbench import resolve_architectures

    try:
        resolve_architectures(request.architectures)
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from None
    with _lock:
        if _state["run"]["status"] == "running":
            raise HTTPException(409, "a run is already in progress")
        _state["run"] = {**_idle, "status": "running", "stage": "starting", "progress": 0.0,
                         "started_at": time.time()}
        threading.Thread(target=_run, args=(request,), daemon=True).start()
    return {"started": True}


@app.get("/api/status")
def status() -> dict:
    return {"run": _state["run"]}


@app.get("/api/report", response_class=PlainTextResponse)
def report() -> str:
    """The report the run wrote, from disk — the page shows exactly the file, not a second rendering of it."""
    path = ((_state["run"].get("result") or {}).get("paths") or {}).get("report")
    if not path or not Path(path).is_file():
        raise HTTPException(404, "no report yet")
    return Path(path).read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
