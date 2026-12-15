"""The dashboard: the three decisions side by side, and a query box that runs the inference and the checks again.

    python examples/end_to_end/veriphysics_trust_challenge/06_dashboard.py --port 8130

The page is served from ``results/dashboard`` by a small ``http.server``; the 3-D view is the library's own three.js
viewer (:func:`pinneapple_tools.visualization.studio.web.web_viewer`) with the scene written from the prediction the
page is showing. ``/api/query?slant=..&clearance=..&speed=..`` reruns both models on the lattice, the whole check
battery and the contract, and rewrites the scene -- so the numbers on the page and the picture above them come from
the same evaluation, every time.

It is deliberately a demonstrator and not a product: no accounts, no queue, one model per process, and the reference
comparison is a lookup in the campaign rather than a new solve (the solve button belongs to the app that owns the
solver).
"""
from __future__ import annotations

import json
import os
import pickle
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import config, models, scenarios, viz3d, volume
from .checks import FieldCase

__all__ = ["build", "serve", "state"]

STATE: dict[str, Any] = {}


def state() -> dict[str, Any]:
    """The fitted models, the dataset and the domain, loaded once per process."""
    if STATE:
        return STATE
    with open(os.path.join(config.RESULTS, "models.json")) as f:
        state_models = json.load(f)
    ds = models.build_dataset()
    with open(os.path.join(config.RUNS, "models", "A.pkl"), "rb") as f:
        pipe_a = pickle.load(f)
    with open(os.path.join(config.RUNS, "models", "B.pkl"), "rb") as f:
        pipe_b = pickle.load(f)
    domain = scenarios.build_domain(ds, state_models["loo"], state_models["domain_rule"])
    STATE.update({"ds": ds, "models_json": state_models, "A": pipe_a, "B": pipe_b, "domain": domain})
    return STATE


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    try:
        import numpy as np
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
    except Exception:  # noqa: BLE001 - numpy is present; this is only a conversion helper
        pass
    return obj


def _reference(params: dict[str, float], st: dict[str, Any]) -> tuple[FieldCase | None, dict]:
    """The campaign's own run of this design, when the design is one the campaign measured."""
    ds = st["ds"]
    for rid in ds.ids:
        i = ds.ids.index(rid)
        p = {k: float(ds.X[i, j]) for j, k in enumerate(models.INPUTS)}
        if all(abs(p[k] - params[k]) < 1e-9 for k in models.INPUTS):
            return (FieldCase(id=rid, params=p, U=ds.fields["U"][i].reshape(-1, 3), p=ds.fields["p"][i],
                              inside=(np.asarray(ds.fields["inside"][i], bool) if "inside" in ds.fields
                                      else np.zeros(len(volume.lattice().points), bool)),
                              cp=ds.fields["cp"][i],
                              cd=float(ds.Y[i, 0]), cl=float(ds.Y[i, 1]), cd_pressure=float(ds.Y[i, 2]),
                              source="reference"), {})
    return None, {}


def query(params: dict[str, float], model: str = "A") -> dict[str, Any]:
    """Run one query through the whole pipeline: prediction, reference lookup, battery, contract, verdict."""
    st = state()
    pipe = st[model]
    inside = models.body_mask(st["ds"], params)        # a geometry lookup, not part of the model's cost
    # three passes and the median: a single pass in a process that has just built a scene reports the collector's
    # work as much as the model's, and a number that swings by 10x is not a measurement
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        pred = pipe.query(params, rid=f"live-{model}", inside=inside)
        t.append(1e3 * (time.perf_counter() - t0))
    t.sort()
    inference_ms = t[1]
    ref, _ = _reference(params, st)
    out = scenarios.decide(pred, ref, st["domain"], None, label=f"live query on model {model}")
    out["inference_ms"] = inference_ms
    scene = viz3d.scene(pred, label=f"model {model}")
    from pinneapple_tools.visualization.studio.web import web_viewer
    web_viewer(scene, os.path.join(config.RESULTS, "dashboard", "viewers", "live"), title=f"Model {model}")
    out["scene"] = "viewers/live/"
    return out


# ── the static page ─────────────────────────────────────────────────────────────────────────────────────────
def build() -> str:
    """Write the viewers for the three declared scenarios and the page that shows them."""
    from pinneapple_tools.visualization.studio.web import web_viewer

    st = state()
    ds, mj = st["ds"], st["models_json"]
    with open(os.path.join(config.RESULTS, "scenarios.json")) as f:
        scen = json.load(f)
    out_dir = os.path.join(config.RESULTS, "dashboard")
    os.makedirs(out_dir, exist_ok=True)

    cards = []
    for key in ("A", "B", "C"):
        d = scen[key]
        params = {k: float(v) for k, v in d["params"].items()}
        pipe = st[d.get("evidence_model") or "A"]
        pred = pipe.query(params, rid=key, inside=models.body_mask(ds, params))
        sc = viz3d.scene(pred, label=f"Model {key}")
        web_viewer(sc, os.path.join(out_dir, "viewers", key), title=f"Model {key}")
        cards.append({"key": key, "state": d["state"], "reason": d["reason"], "params": params,
                      "checks": d["report"]["results"], "contract": d["contract"],
                      "scalars": d["scalars"], "reference": d["reference_scalars"],
                      "domain": d["domain"], "scene": f"viewers/{key}/"})
    html = _page(cards, mj)
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def _page(cards: list[dict], models_json: dict) -> str:
    """The page: a plain template with placeholders, so no brace of the CSS or the JavaScript is ever formatted."""
    data = json.dumps(_jsonable(cards))
    timing = models_json.get("timing") or {}
    if timing:
        ms = ", ".join(f"{k} {1e3 * v['median_s']:.1f} ms" for k, v in sorted(timing.items()))
        note = (f"Measured here: one inference (field plus scalars, {timing[sorted(timing)[0]]['n_points']} lattice "
                f"points) takes {ms} median over {timing[sorted(timing)[0]]['repeats']} repeats; a reference solve of "
                f"the same case takes minutes. Speed is not the claim.")
    else:
        note = "Inference time was not recorded by stage 2 in this run."
    return _TEMPLATE.replace("__CARDS__", data).replace("__TIMING__", note)


_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>VeriPhysics - Ahmed body</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root { --ground:#060910; --panel:#0d131b; --ink:#eef2f5; --muted:#8d9aa8; --line:#1f2933; --blue:#33c8b8;
         --rust:#e9a23d; --amber:#f4bb6b; --green:#3ddc84; }
 * { box-sizing:border-box; }
 body { margin:0; background:var(--ground); color:var(--ink); font:14px/1.5 -apple-system,BlinkMacSystemFont,
        "Inter","Helvetica Neue",Arial,sans-serif; }
 header { display:flex; align-items:baseline; gap:18px; padding:18px 26px; border-bottom:1px solid var(--line); }
 h1 { font-size:18px; margin:0; letter-spacing:.2px; }
 .tag { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.12em; }
 main { display:grid; grid-template-columns: minmax(0,1.6fr) minmax(360px,1fr); height:calc(100vh - 62px); }
 #stage { position:relative; border-right:1px solid var(--line); }
 iframe { width:100%; height:100%; border:0; background:#000; }
 #tabs { position:absolute; top:14px; left:14px; display:flex; gap:8px; z-index:5; flex-wrap:wrap; }
 #tabs button { background:rgba(22,27,34,.9); color:var(--ink); border:1px solid var(--line); padding:7px 14px;
                border-radius:999px; cursor:pointer; font-size:12.5px; letter-spacing:.04em; }
 #tabs button.on { border-color:var(--blue); box-shadow:0 0 0 1px var(--blue) inset; }
 aside { overflow:auto; padding:20px 22px 40px; }
 .badge { display:inline-block; padding:5px 12px; border-radius:999px; font-size:12px; font-weight:600;
          letter-spacing:.08em; border:1px solid; }
 h2 { font-size:13px; text-transform:uppercase; letter-spacing:.14em; color:var(--muted); margin:26px 0 10px; }
 table { width:100%; border-collapse:collapse; font-size:12.5px; }
 td, th { text-align:left; padding:7px 6px; border-bottom:1px solid var(--line); vertical-align:top; }
 th { color:var(--muted); font-weight:500; font-size:11px; text-transform:uppercase; letter-spacing:.08em; }
 .v { font-variant-numeric:tabular-nums; }
 .pass { color:var(--green); } .fail { color:#e8845a; } .warn { color:var(--amber); }
 .notrun { color:var(--muted); }
 .kv { display:grid; grid-template-columns:auto 1fr; gap:3px 14px; font-size:13px; }
 .kv span:nth-child(odd) { color:var(--muted); }
 input { background:var(--panel); border:1px solid var(--line); color:var(--ink); padding:7px 9px;
         border-radius:7px; width:100%; font-variant-numeric:tabular-nums; }
 button.go { margin-top:12px; width:100%; padding:10px; border-radius:8px; border:1px solid var(--blue);
             background:rgba(0,129,190,.16); color:var(--ink); cursor:pointer; letter-spacing:.05em; }
 .grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
 .note { color:var(--muted); font-size:12px; margin-top:10px; }
</style></head>
<body>
<header><h1>VeriPhysics - Ahmed body trust dashboard</h1>
  <span class="tag">steady RANS / POD surrogates / contract-driven verdict</span></header>
<main>
  <div id="stage">
    <div id="tabs"></div>
    <iframe id="view" src=""></iframe>
  </div>
  <aside>
    <div id="decision"></div>
    <h2>The checks</h2>
    <table id="checks"><thead><tr><th>check</th><th>value</th><th>limit</th><th>status</th></tr></thead>
      <tbody></tbody></table>
    <h2>Query</h2>
    <div class="grid3">
      <label>slant (deg)<input id="slant" type="number" step="0.5"></label>
      <label>clearance (m)<input id="clearance" type="number" step="0.001"></label>
      <label>speed (m/s)<input id="speed" type="number" step="1"></label>
    </div>
    <button class="go" id="run">Run inference and checks</button>
    <div class="note" id="runnote"></div>
    <div class="note">The 3-D scene above is rebuilt from the same prediction: streamlines are integrated through the
    predicted velocity on the sampling lattice, the wake plane is sampled from it, and the skin is the predicted Cp.</div>
    <div class="note">__TIMING__</div>
  </aside>
</main>
<script>
const CARDS = __CARDS__;
let current = "A";
const fmt = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? "-" : Number(v).toFixed(d || 3);
function statusClass(s) {
  return s === "pass" ? "pass" : s === "fail" ? "fail" : s === "warning" ? "warn" : "notrun";
}
function show(key) {
  current = key;
  const c = CARDS.find(x => x.key === key);
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.k === key));
  document.getElementById("view").src = c.scene;
  const s = c.scalars || {}, r = c.reference || {};
  const badgeColor = c.state === "APPROVED" ? "var(--green)" : (c.state === "REJECTED" ? "#e8845a" : "var(--amber)");
  document.getElementById("decision").innerHTML =
    '<span class="badge" style="color:' + badgeColor + ';border-color:' + badgeColor + '">' + c.state + '</span>' +
    '<div class="note">' + c.reason + '</div>' +
    '<div class="kv" style="margin-top:14px">' +
      '<span>CD</span><span class="v">' + fmt(s.CD, 4) + (r.CD ? " (reference " + fmt(r.CD, 4) + ")" : "") + '</span>' +
      '<span>CL</span><span class="v">' + fmt(s.CL, 4) + (r.CL ? " (reference " + fmt(r.CL, 4) + ")" : "") + '</span>' +
      '<span>domain</span><span class="v">' + c.domain.status + " - " + c.domain.reason + '</span>' +
      '<span>nearest measured</span><span class="v">' + fmt(c.domain.distance, 3) + ' (unit cube)</span>' +
    '</div>';
  const tb = document.querySelector("#checks tbody");
  tb.innerHTML = c.checks.map(ch => '<tr><td>' + ch.name + '</td><td class="v">' + fmt(ch.value) +
      '</td><td class="v">' + fmt(ch.threshold) + '</td><td class="' + statusClass(ch.status) + '">' +
      ch.status + '</td></tr>').join("");
  const p = c.params;
  document.getElementById("slant").value = p.slant_deg;
  document.getElementById("clearance").value = p.clearance;
  document.getElementById("speed").value = p.speed;
}
CARDS.forEach(c => {
  const b = document.createElement("button");
  b.textContent = "Model " + c.key + " - " + c.state;
  b.dataset.k = c.key;
  b.onclick = () => show(c.key);
  document.getElementById("tabs").appendChild(b);
});
show("A");
document.getElementById("run").onclick = async () => {
  const q = new URLSearchParams({
    model: current === "B" ? "B" : "A",
    slant: document.getElementById("slant").value,
    clearance: document.getElementById("clearance").value,
    speed: document.getElementById("speed").value,
  });
  document.getElementById("runnote").textContent = "running...";
  const t0 = performance.now();
  const res = await fetch("/api/query?" + q).then(r => r.json());
  document.getElementById("runnote").textContent =
    "verdict " + res.state + " - inference " + fmt(res.inference_ms, 1) + " ms - round trip " +
    ((performance.now() - t0) / 1000).toFixed(1) + " s (the scene is rebuilt in that round trip)";
  const card = {key: "live", state: res.state, reason: res.reason, params: res.params, checks: res.report.results,
                scalars: res.scalars, reference: res.reference_scalars, domain: res.domain, scene: res.scene};
  const i = CARDS.findIndex(x => x.key === "live");
  if (i >= 0) CARDS[i] = card; else CARDS.push(card);
  if (!document.querySelector('#tabs button[data-k="live"]')) {
    const btn = document.createElement("button");
    btn.textContent = "Live query";
    btn.dataset.k = "live";
    btn.onclick = () => show("live");
    document.getElementById("tabs").appendChild(btn);
  }
  show("live");
};
</script>
</body></html>
"""


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=os.path.join(config.RESULTS, "dashboard"), **kw)

    def do_GET(self):                                                     # noqa: N802 - http.server API
        if self.path.startswith("/api/query"):
            self._api()
            return
        super().do_GET()

    def _api(self) -> None:
        q = parse_qs(urlparse(self.path).query)
        params = {k: float(q[k][0]) for k in ("slant", "clearance", "speed") if k in q}
        params = {"slant_deg": params.get("slant", 25.0), "clearance": params.get("clearance", 0.05),
                  "speed": params.get("speed", 60.0)}
        payload = _jsonable(query(params, model=q.get("model", ["A"])[0]))
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):                                            # quiet
        pass


def serve(port: int = 8130) -> None:
    index = build()
    print(f"dashboard: {index}")
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    print(f"open http://127.0.0.1:{port}/  (ctrl-c to stop)")
    try:
        while True:
            t.join(1.0)
    except KeyboardInterrupt:
        httpd.shutdown()
