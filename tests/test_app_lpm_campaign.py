"""LPM Campaign app (apps/lpm_campaign): the campaign's state, its figures and the queue's write side.

The app is a front door to the campaign directory, so what matters is what it will and will not reach: the configured
root and below, nothing else; the same state document the local panel reads; and a queue that refuses a job it cannot
run (a dependency that is not there) instead of writing it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def campaign(tmp_path, monkeypatch):
    """A campaign with one finished family, one figure and an empty queue."""
    (tmp_path / "pp_wing3d" / "model" / "figures").mkdir(parents=True)
    (tmp_path / "pp_wing3d" / "model" / "card.json").write_text(json.dumps({
        "family": {"name": "pp_wing3d", "title": "asa", "dim": 3, "field_names": ["cp"]},
        "dataset": {"n_designs": 1240, "n_geometries": 440},
        "split": {"holdout_fraction": 0.25, "seed": 0},
        "held_out": {"relative_l2": 0.31, "constant_field_baseline_relative_l2": 0.95, "tolerance": 0.10,
                     "within_tolerance": False, "n_designs": 300, "n_points": 288000}}, indent=1), encoding="utf-8")
    (tmp_path / "pp_wing3d" / "model" / "refinement.json").write_text(
        json.dumps({"round": 1, "added": 40, "held_out_relative_l2": 0.28}), encoding="utf-8")
    (tmp_path / "pp_wing3d" / "model" / "figures" / "loss.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (tmp_path / "report").mkdir()
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "queue.json").write_text(json.dumps({"schema": "pinneapple.lpm.queue/1", "jobs": []}),
                                                   encoding="utf-8")
    monkeypatch.setenv("LPM_CAMPAIGN_DIR", str(tmp_path))
    monkeypatch.setenv("LPM_USER", "")
    monkeypatch.setenv("LPM_PASSWORD", "")
    sys.path.insert(0, str(ROOT / "apps" / "lpm_campaign"))
    for module in [m for m in list(sys.modules) if m.startswith("lpm_campaign")]:
        del sys.modules[module]
    import lpm_campaign.api as api
    api.CAMPAIGNS = tmp_path
    with TestClient(api.app) as client:
        yield client, tmp_path


def api_catalogue():
    """The catalogue the app serves, which is the panel's: the count is never written down here."""
    from benchmarks import lpm_monitor

    return lpm_monitor.catalogue()


def test_health_says_which_campaign_it_reads(campaign):
    client, root = campaign
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["exists"] is True and body["root"] == str(root)


def test_the_page_is_the_panel_and_its_state_is_the_campaign(campaign):
    client, root = campaign
    assert "Large Physics Model" in client.get("/").text
    state = client.get("/state.json").json()
    assert state["summary"]["families"] == len(api_catalogue())   # every design space, always
    row = next(r for r in state["families"] if r["name"] == "pp_wing3d")
    assert row["held_out"] == 0.31 and row["refinement"]["added"] == 40
    assert state["queue"]["present"] is True


def test_one_family_and_its_figures(campaign):
    client, root = campaign
    body = client.get("/api/family/pp_wing3d").json()
    assert body["card"]["held_out"]["relative_l2"] == 0.31 and body["refinement"]["round"] == 1
    assert body["figures"] == ["loss.png"]
    assert client.get("/figure/pp_wing3d/loss.png").content.startswith(b"\x89PNG")
    assert client.get("/api/family/pp_nao_existe").status_code == 404


def test_nothing_outside_the_campaign_directory_is_reachable(campaign):
    client, root = campaign
    assert client.get("/state.json", params={"out": "/etc"}).status_code == 400
    assert client.get("/figure/pp_wing3d/../../../etc/passwd").status_code in (400, 404)
    assert client.get("/api/family/..").status_code in (400, 404)


def test_a_job_is_queued_and_a_bad_one_is_refused(campaign):
    client, root = campaign
    queued = client.post("/api/queue", json={"title": "comparar a asa com o SHIFT", "id": "wing3d-shift",
                                             "command": ["python3.11", "-m", "benchmarks.lpm_compare"]})
    assert queued.status_code == 200 and queued.json()["id"] == "wing3d-shift"
    document = json.loads((root / "queue" / "queue.json").read_text(encoding="utf-8"))
    assert document["jobs"][0]["status"] == "pending" and document["jobs"][0]["command"][0] == "python3.11"
    # the same id twice, and a dependency that is not in the queue, are both refused rather than written
    assert client.post("/api/queue", json={"title": "de novo", "id": "wing3d-shift",
                                          "command": ["true"]}).status_code == 409
    assert client.post("/api/queue", json={"title": "depende do nada", "command": ["true"],
                                          "depends_on": ["nao-existe"]}).status_code == 400
    assert len(json.loads((root / "queue" / "queue.json").read_text(encoding="utf-8"))["jobs"]) == 1
