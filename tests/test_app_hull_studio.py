"""Hull Studio (apps/hull_studio): the conversation that builds a case, and a run end to end in replay mode.

The solver is not run here. What is exercised is the part that can be wrong without anyone noticing: does the reader
put the numbers where the case expects them, does it stop asking once it has them, does the run refuse an incomplete
case, and does a replay hand back the three things the interface opens (the 3-D scene, the page, the parecer)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "apps" / "hull_studio"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT))


def _recorded_run(tmp: Path) -> Path:
    """A folder shaped like the example's output: it only has to have the files the app replays."""
    (tmp / "scene").mkdir(parents=True)
    (tmp / "dashboard.html").write_text("<!doctype html><title>recorded</title>")
    (tmp / "scene" / "scene.html").write_text("<!doctype html><title>scene</title>")
    (tmp / "veriphysics.html").write_text("<!doctype html><title>parecer</title>")
    (tmp / "hull_cp.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp / "pipeline.json").write_text(json.dumps({
        "status": "failed", "reason": "VP-001", "reference": {"Rt": 2.1, "Rt_settled": 59.0},
        "steps": [{"name": "reference CFD", "text": "interFoam", "seconds": 3.5}]}))
    return tmp


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    replay = _recorded_run(tmp_path_factory.mktemp("recorded"))
    os.environ["HULLSTUDIO_DATA"] = str(tmp_path_factory.mktemp("data"))
    os.environ["HULLSTUDIO_REPLAY"] = str(replay)
    os.environ.pop("HULLSTUDIO_LIVE", None)
    for m in [m for m in sys.modules if m.startswith("hull_studio")]:
        del sys.modules[m]
    from hull_studio.api import app
    return TestClient(app)


def _asks_route(text: str) -> bool:
    """The conversation answers in the language of the last message; the question, not the language, is what matters."""
    return "corpo duplo" in text or "double body" in text


def _asks_level(text: str) -> bool:
    return "malha" in text or "mesh" in text


def _say(c, messages, text):
    msgs = list(messages) + [{"role": "user", "content": text}]
    r = c.post("/v1/chat", json={"messages": msgs})
    assert r.status_code == 200, r.text
    return msgs, r.json()


def test_the_reader_takes_the_numbers_a_sentence_carries():
    from hull_studio.chat import read_message

    got = read_message("resistência de um casco Wigley a Fr 0,27, quero ver a onda")
    assert got["Fr"] == 0.27 and got["L_B"] == 10.0 and got["route"] == "reference"
    got = read_message("L/B 6.5, B/T 3.0, cb 0.55, froude 0.25, rota rápida")
    assert (got["L_B"], got["B_T"], got["cb"], got["Fr"], got["level"]) == (6.5, 3.0, 0.55, 0.25, "quick")


def test_the_conversation_asks_for_what_is_missing_and_then_stops_asking():
    from hull_studio.chat import Session, reply

    s = Session()
    out = reply(s, "quero a resistência de um casco")
    assert not out["ready"] and ("L/B" in out["reply"] or "casco" in out["reply"].lower())
    out = reply(s, "Wigley")                       # the preset brings its own Froude number (0.30)
    assert not out["ready"] and _asks_route(out["reply"])
    out = reply(s, "os dois")
    assert not out["ready"] and _asks_level(out["reply"])
    out = reply(s, "padrão")
    assert out["ready"], out
    assert out["slots"] == {"L_B": 10.0, "B_T": 1.6, "cb": pytest.approx(4 / 9), "Fr": 0.30,
                            "route": "both", "level": "standard"}
    assert "U = " in out["plan"]

    # a person who gives the ratios but no speed is asked for the speed, and only that
    only = Session()
    out = reply(only, "L/B 6.5, B/T 3.0, cb 0.55")
    assert not out["ready"] and "Froude" in out["reply"] and "L/B" not in out["reply"]
    out = reply(only, "Fr 0.27")
    assert not out["ready"] and _asks_route(out["reply"])
    out = reply(only, "corpo duplo, rápido")
    assert out["ready"] and out["slots"]["route"] == "screening" and out["slots"]["level"] == "quick"
    hull, speed = only.design()
    assert speed == pytest.approx(hull.speed_for_froude(0.27))


def test_a_number_outside_the_family_is_refused_in_the_conversation_not_at_the_run():
    from hull_studio.chat import Session, reply

    s = Session()
    out = reply(s, "casco Wigley L/B 40 a Fr 0.9")
    assert not out["ready"]
    assert "outside" in out["reply"] and "L_B" in out["reply"] and "Fr" in out["reply"]
    assert "L_B" not in out["slots"] and "Fr" not in out["slots"]


def test_the_api_is_stateless_over_the_transcript(client):
    msgs, out = _say(client, [], "casco Wigley a Fr 0,27")
    assert out["slots"]["Fr"] == 0.27 and out["mode"] == "replay"
    msgs, out = _say(client, msgs, "os dois, malha padrão")
    assert out["ready"] and out["slots"]["route"] == "both"
    assert out["estimate_minutes"]["reference"] > 0 and out["estimate_minutes"]["screening"] > 0
    # replaying the same transcript again gives the same answer: nothing is kept on the server
    again = client.post("/v1/chat", json={"messages": msgs}).json()
    assert again["slots"] == out["slots"]


def test_an_incomplete_case_is_refused_before_a_job_is_queued(client):
    r = client.post("/v1/run", json={"slots": {"Fr": 0.27}})
    assert r.status_code == 422


def test_the_run_returns_the_three_panes_of_a_recorded_execution(client):
    slots = {"L_B": 10.0, "B_T": 1.6, "cb": 4 / 9, "Fr": 0.27, "route": "both", "level": "standard"}
    r = client.post("/v1/run", json={"slots": slots})
    assert r.status_code == 200, r.text
    job = r.json()
    jid = job.get("job_id") or job["id"]
    for _ in range(120):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(0.1)
    assert j["status"] == "done", j
    res = j["result"]
    assert res["mode"] == "replay" and res["status"] == "failed"
    assert res["dashboard"].startswith("/runs/") and res["scene"].endswith("scene.html")
    # the artefacts the panes point at are actually served
    for url in (res["dashboard"], res["scene"], res["dossier"]):
        assert client.get(url).status_code == 200, url
    assert client.get(res["dashboard"]).text == "<!doctype html><title>recorded</title>"


def test_the_health_and_meta_are_public_and_say_which_mode_this_install_is_in(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["replay"] is True and h["live"] is False
    m = client.get("/api/meta").json()
    assert {v["name"] for v in m["variables"]} == {"L_B", "B_T", "cb", "Fr"}
    assert m["meshes"]["screening"] and m["meshes"]["reference"]
    assert "does not replace CFD" in m["what_it_is"]
