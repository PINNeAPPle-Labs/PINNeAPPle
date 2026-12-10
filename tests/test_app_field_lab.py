"""Field Surrogate Lab app (apps/field_lab): HTTP smoke test — the description, an upload, and one real run with its
VeriPhysics verification."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _corpus(folder: Path, *, cases: int = 6, points: int = 24) -> Path:
    """A tiny open dataset: one folder, a dataset.json, and the npz files it names."""
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = []
    for i in range(cases):
        xy = rng.uniform(0, 1, (points, 2))
        q = 0.005 + 0.004 * (i % 3)
        rpm = 1450.0 + 800 * (i // 3)
        np.savez(folder / "cases" / f"c{i}.npz", xy=xy,
                 p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)) + rpm / 100.0,
                 u=np.sin(2 * np.pi * xy[:, 0]) * q, v=np.cos(2 * np.pi * xy[:, 1]) * q)
        entries.append({"id": f"c{i}", "geometry_id": f"g{i % 3}", "path": f"cases/c{i}.npz",
                        "design": {"flow_rate_m3s": q, "rpm": rpm}})
    doc = {"schema": "pinneapple-open-dataset-v1", "name": "toy-pump", "format": "npz", "coordinates": "xy",
           "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
           "design": ["flow_rate_m3s", "rpm"],
           "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
           "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}
    path = folder / "dataset.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("flab-data")
    return folder, _corpus(folder)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["FLAB_DATA_DIR"] = str(tmp_path_factory.mktemp("flab-out"))
    sys.path.insert(0, str(ROOT / "apps" / "field_lab"))
    from field_lab.api import app
    return TestClient(app)


def _wait(c, timeout=300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        run = c.get("/api/status").json()["run"]
        if run["status"] in ("done", "error"):
            return run
        time.sleep(0.3)
    raise TimeoutError(run)


def test_health_meta_and_the_page(client):
    assert client.get("/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert {"transolver", "geotransolver"} <= {a["name"] for a in meta["architectures"]}
    assert meta["defaults"]["architectures"] == ["transolver", "geotransolver"]
    assert "airfrans" in {p["dataset_id"] for p in meta["fluidsbench"]}       # the open FluidsBench sets, by name
    assert meta["format"] == "pinneapple-open-dataset-v1"
    page = client.get("/")
    assert page.status_code == 200 and "Field Surrogate Lab" in page.text


def test_a_sound_description_is_read_back_as_its_manifest(client, data):
    folder, _ = data
    ok = client.post("/api/validate", params={"path": str(folder)}).json()
    assert ok["ok"] and ok["missing_files"] == []
    assert ok["manifest"]["n_cases"] == 6 and ok["manifest"]["splits"]["test"] >= 1
    assert list(ok["manifest"]["fields"]) == ["pressure", "velocity_x", "velocity_y"]
    # a folder is the same thing as the file inside it
    assert client.post("/api/validate", params={"path": str(folder / "dataset.json")}).json()["ok"]


def test_a_description_that_cannot_hold_is_reported_line_by_line(client, tmp_path):
    broken = {"schema": "pinneapple-open-dataset-v1", "name": "", "format": "npz", "coordinates": "",
              "fields": {}, "cases": [], "splits": {"fractions": [0.5, 0.25, 0.25]}}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    out = client.post("/api/validate", params={"path": str(tmp_path)}).json()
    assert not out["ok"]
    text = "\n".join(out["problems"])
    assert "name is required" in text and "coordinates is required" in text and "cases is required" in text
    assert client.post("/api/validate", params={"path": str(tmp_path / "nowhere")}).status_code == 400


def test_the_description_alone_travels_ahead_of_its_data(client, data):
    """Sending just the dataset.json is checked as a description: the cases name files that are not here yet."""
    _, spec = data
    with open(spec, "rb") as f:
        out = client.post("/api/validate", files={"file": ("dataset.json", f, "application/json")}).json()
    assert out["ok"] and out["manifest"] is None
    assert out["summary"]["n_cases"] == 6 and out["summary"]["fields"] == ["pressure", "velocity_x", "velocity_y"]
    assert len(out["missing_files"]) == 6 and "have to be next to it" in out["note"]
    bad = client.post("/api/validate", files={"file": ("dataset.json", b"{not json", "application/json")}).json()
    assert not bad["ok"] and "JSONDecodeError" in bad["problems"][0]


def test_a_run_trains_files_the_table_and_passes_the_gates(client, data):
    folder, _ = data
    body = {"path": str(folder), "architectures": ["transolver_lite"], "epochs": 4, "seeds": [0],
            "budget_seconds": 20.0, "tolerance": 0.5, "max_nodes": 128}
    assert client.post("/api/run", json=body).status_code == 202
    assert client.post("/api/run", json=body).status_code == 409       # one at a time
    run = _wait(client)
    assert run["status"] == "done", run.get("error")
    result = run["result"]
    assert result["paths"]["leaderboard"].endswith("leaderboard.md")
    assert [row["architecture"] for row in result["rows"]] == ["transolver_lite"]
    assert result["rows"][0]["rel_l2_mean"] is not None
    v = result["verification"]
    assert v["model"] == "transolver_lite" and v["verdict"] in ("APPROVED", "FAILED")
    assert {g["field"] for g in v["gates"]} == {"pressure", "velocity_x", "velocity_y"}
    assert v["verdict"] == ("FAILED" if any(g["passed"] is False for g in v["gates"]) else "APPROVED")
    assert all(g["gate"] == "accuracy" and g["passed"] is not None for g in v["gates"])
    report = client.get("/api/report").text
    assert report.startswith("# Surrogate experiment") and "transolver_lite" in report
    assert client.get("/api/status").json()["run"]["dataset"]["name"] == "toy-pump"


def test_an_unknown_architecture_is_refused_before_anything_starts(client, data):
    folder, _ = data
    out = client.post("/api/run", json={"path": str(folder), "architectures": ["transolvr"]})
    assert out.status_code == 422 and "Available" in out.json()["detail"]
