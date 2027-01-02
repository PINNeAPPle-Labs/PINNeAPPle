"""pinneapple_studio: the inventory, the classification of every public symbol as a tool, forms, status from tests,
search in Portuguese and English, requirements, the gallery, the job runner and the JSON API.

Most tests build a small repository in a temporary folder (``PINNEAPPLE_ROOT``); the ones marked "real" read this
checkout."""
from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from pinneapple_studio import classify as C
from pinneapple_studio import requirements as R
from pinneapple_studio import runner
from pinneapple_studio.search import Index, expand, tokens

ROOT = Path(__file__).resolve().parents[1]


def _w(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A tiny checkout: one library package with each kind of tool, tests, an example, prose and a glossary."""
    r = tmp_path / "repo"
    _w(r / "pyproject.toml", """
        [project]
        name = "demo"
        version = "0.0.1"
        [project.optional-dependencies]
        cad = ["cadquery>=2"]
    """)
    _w(r / "pinneapple" / "__init__.py", '__version__ = "0.0.1"\n_LAZY_ATTRS = {"fin_heat": ("pinneapple_demo.heat", '
                                         '"fin_heat")}\n')
    _w(r / "pinneapple_catalog" / "__init__.py", "")
    _w(r / "pinneapple_catalog" / "methods.py", "def _m(*a):\n    return a\n")
    _w(r / "pinneapple_catalog" / "method_status.json", json.dumps({"methods": {}}))
    _w(r / "pinneapple_demo" / "__init__.py", '"""Demo package."""\n')
    _w(r / "pinneapple_demo" / "heat.py", '''
        """Heat transfer helpers."""
        from __future__ import annotations

        from dataclasses import dataclass
        from typing import Literal

        import numpy as np


        @dataclass
        class FinDesign:
            length: float
            thickness: float = 0.002


        def fin_heat(h: float, k: float, design: FinDesign, mode: Literal["tip", "adiabatic"] = "tip") -> float:
            """Heat through a fin.

            h: convection coefficient [W/m2K]
            k: conductivity of the fin [W/mK]
            """
            return h * k * design.length


        def mean_temperature(T: np.ndarray) -> float:
            """Mean of a temperature field [K]."""
            return float(np.mean(T))


        def apply_model(model, x: float):
            return model(x)


        class FinError(ValueError):
            pass


        class FinStudy:
            def __init__(self, n: int = 3):
                self.n = n

            def run(self) -> list[float]:
                return [float(i) for i in range(self.n)]
    ''')
    _w(r / "pinneapple_demo" / "_internal.py", "def helper(x):\n    return x\n")
    _w(r / "pinneapple_demo" / "cli.py", "def main(argv=None):\n    return 0\n")
    _w(r / "tests" / "test_heat.py", '''
        from pinneapple_demo.heat import FinDesign, fin_heat, mean_temperature


        def test_fin_against_reference():
            reference = 2.0
            assert fin_heat(1.0, 2.0, FinDesign(1.0)) == reference


        def test_mean_runs():
            assert mean_temperature([1.0, 3.0]) == 2.0
    ''')
    _w(r / "examples" / "fins" / "run_fins.py", '''
        import pinneapple as pp
        import cadquery
        from pinneapple_demo.heat import FinStudy

        print(pp.fin_heat, FinStudy().run(), cadquery)
    ''')
    _w(r / "examples" / "fins" / "experiment.json", json.dumps({"title": "Fins", "description": "A fin study",
                                                                 "domain": "thermal", "scripts": ["run_fins.py"],
                                                                 "metrics": [], "params": {}}))
    _w(r / "docs" / "pt" / "_mapa" / "prosa" / "pinneapple_demo.json", json.dumps({
        "pacote": "pinneapple_demo", "objetivo": "Pacote de demonstração.", "limitacoes": ["Só exemplo."],
        "modulos": {"pinneapple_demo.heat": "Ajudantes de transferência de calor."},
        "simbolos": {"pinneapple_demo.heat:fin_heat": "Calor que passa por uma aleta.",
                     "pinneapple_demo.heat:gone": "Símbolo que não existe mais."}}))
    _w(r / "docs" / "pt" / "_mapa" / "glossario.json", json.dumps([{"termo": "Aleta (fin)", "definicao": "x"}]))
    for d in ("apps", "scripts", "benchmarks", ".github/workflows"):
        (r / d).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PINNEAPPLE_ROOT", str(r))
    monkeypatch.setenv("PINNEAPPLE_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(r))
    for m in [m for m in sys.modules if m.startswith("pinneapple_demo")]:
        del sys.modules[m]
    return r


@pytest.fixture()
def cat(repo):
    from pinneapple_studio import catalog
    return catalog.build(repo)


def test_every_symbol_gets_a_category_with_the_reason(cat):
    t = cat["tools"]
    assert t["pinneapple_demo.heat:fin_heat"]["category"] == "executable"          # FinDesign is a nested form
    assert t["pinneapple_demo.heat:mean_temperature"]["category"] == "executable"  # an array is a list of numbers
    assert t["pinneapple_demo.heat:FinStudy"]["category"] == "executable"
    assert t["pinneapple_demo.heat:apply_model"]["category"] == "composite"
    assert "no type annotation" in t["pinneapple_demo.heat:apply_model"]["category_reason"]
    assert t["pinneapple_demo.heat:FinError"]["category"] == "reference"
    assert t["pinneapple_demo.heat:FinDesign"]["category"] == "reference"          # a plain data record
    assert t["pinneapple_demo._internal:helper"]["category"] == "reference"
    assert t["pinneapple_demo.cli:main"]["category"] == "reference"
    assert all(x["category"] in C.CATEGORIES and x["category_reason"] for x in t.values())


def test_form_has_types_units_defaults_and_nested_objects(cat):
    f = cat["tools"]["pinneapple_demo.heat:fin_heat"]["form"]
    assert f["required"] == ["h", "k", "design"]
    assert f["properties"]["h"]["x-unit"] == "W/m2K" and f["properties"]["h"]["type"] == "number"
    assert f["properties"]["mode"] == {"enum": ["tip", "adiabatic"], "default": "tip",
                                       "x-annotation": "Literal['tip', 'adiabatic']"}
    d = f["properties"]["design"]
    assert d["x-class"] == "pinneapple_demo.heat:FinDesign" and d["required"] == ["length"]
    assert C.valid_form(f) == []


def test_status_is_earned_from_tests_and_examples(cat):
    t = cat["tools"]
    assert t["pinneapple_demo.heat:fin_heat"]["status"] == "verified"         # compared with a reference
    assert t["pinneapple_demo.heat:mean_temperature"]["status"] == "tested"
    assert t["pinneapple_demo.heat:FinStudy"]["status"] == "discovered"       # only an example uses it
    assert t["pinneapple_demo.heat:FinStudy"]["examples"] == ["fins"]
    assert t["pinneapple_demo.heat:fin_heat"]["examples"] == ["fins"]          # through pp.fin_heat


def test_prose_is_shown_whole_and_stale_prose_is_listed(cat):
    assert cat["tools"]["pinneapple_demo.heat:fin_heat"]["pt"] == "Calor que passa por uma aleta."
    assert cat["tools"]["pinneapple_demo.heat:mean_temperature"]["pt"] == ""    # no prose: nothing is made up
    assert cat["packages"]["pinneapple_demo"]["pt"]["limitacoes"] == ["Só exemplo."]
    assert cat["prose_unmatched"]["symbols"] == ["pinneapple_demo.heat:gone"]


def test_search_in_portuguese_and_english(cat):
    idx = Index(cat)
    assert idx.search("calor na aleta")[0]["id"] == "pinneapple_demo.heat:fin_heat"
    assert idx.search("fin heat")[0]["id"] == "pinneapple_demo.heat:fin_heat"
    assert {h["id"] for h in idx.search("", category="reference")} >= {"pinneapple_demo.heat:FinError"}
    assert "thermal" in idx.facets()["area"]
    assert "heat" in expand(tokens("calor"))


@pytest.mark.parametrize("pt,en", [
    ("carro na lama, patinagem e afundamento do pneu", {"mud", "slip", "sinkage", "tyre", "tire"}),
    ("vazamento num duto de água", {"leak", "pipe", "water"}),
    ("dispersão de CO2 numa sala com ventilação", {"dispersion", "room", "ventilation"}),
    ("trocador casco e tubos com óleo", {"exchanger", "shell", "tubes", "oil"}),
    ("controlador do forno com sobressinal e acomodação", {"controller", "furnace", "overshoot", "settling"}),
    ("energia de ativação da cinética", {"energy", "activation", "kinetics", "arrhenius"}),
    ("fator pré-exponencial e constantes de velocidade", {"exponential", "constants"}),
    ("viga em balanço com carga e flecha", {"beam", "cantilever", "load", "deflection"}),
])
def test_portuguese_engineering_goals_reach_english_words(pt, en):
    """The words of the Engineer's battery (#1168): a Portuguese goal must reach the English docstrings."""
    assert en <= set(expand(tokens(pt)))


def test_requirements_name_the_fix(repo):
    rows = R.check(R.requirements([repo / "examples" / "fins" / "run_fins.py"], repo))
    cad = next(r for r in rows if r["name"] == "cadquery")
    assert cad["fix"] == 'pip install -e ".[cad]"'
    assert not any(r["name"] in ("pinneapple", "pinneapple_demo") for r in rows)
    src = "import subprocess\nsubprocess.run(['simpleFoam'])\nimport os\nos.environ['MY_API_KEY']\n"
    (repo / "x.py").write_text(src)
    kinds = {r["kind"]: r for r in R.requirements([repo / "x.py"], repo)}
    assert kinds["program"]["name"] == "OpenFOAM" and kinds["credential"]["name"] == "MY_API_KEY"


def test_gallery_blocks_with_the_reason_and_the_command(repo, monkeypatch):
    from pinneapple_studio import gallery
    monkeypatch.setattr(gallery, "_flow_rows", lambda: ({}, [], {}))
    monkeypatch.setattr(R.importlib.util, "find_spec", lambda name: None if name == "cadquery" else object())
    e = next(x for x in gallery.entries(repo) if x["key"] == "fins")
    assert e["state"] == "blocked" and e["title"] == "Fins"
    assert e["blocked_by"][0]["fix"] == 'pip install -e ".[cad]"'


def test_gallery_carries_the_cinema_of_an_app(repo, monkeypatch):
    """An app with a ``cinema.json`` shows up in the gallery with its video products; one without shows none."""
    from pinneapple_studio import gallery
    monkeypatch.setattr(gallery, "_flow_rows", lambda: ({}, [], {}))
    _w(repo / "apps" / "hotspot" / "README.md", "# Hotspot\n\nA board.\n")
    _w(repo / "apps" / "hotspot" / "cinema.json", json.dumps({"products": [
        {"id": "short-9x16", "repo": "site", "path": "midia/05.mp4", "sha256": "a" * 64,
         "duration_s": 5.2, "width": 1080, "height": 1920}]}))
    _w(repo / "apps" / "plain" / "README.md", "# Plain\n\nNo video.\n")
    ent = {x["id"]: x for x in gallery.entries(repo)}
    assert ent["app:hotspot"]["cinema"]["products"][0]["id"] == "short-9x16"
    assert ent["app:hotspot"]["state"] == "app"
    assert ent["app:plain"]["cinema"] == {}


def test_job_environment_has_no_secrets(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/db")
    monkeypatch.setenv("SOME_RANDOM_VAR", "y")
    env = runner.clean_env()
    assert "GITHUB_TOKEN" not in env and "DATABASE_URL" not in env and "SOME_RANDOM_VAR" not in env
    assert env["MPLBACKEND"] == "Agg" and "PATH" in env


def test_form_values_become_call_arguments(cat):
    import numpy as np
    form = cat["tools"]["pinneapple_demo.heat:fin_heat"]["form"]
    args = runner.build_inputs(form, {"h": 10.0, "k": 2.0, "design": {"length": 0.5}})
    assert type(args["design"]).__name__ == "FinDesign" and args["design"].length == 0.5
    form2 = cat["tools"]["pinneapple_demo.heat:mean_temperature"]["form"]
    assert isinstance(runner.build_inputs(form2, {"T": [1, 2]})["T"], np.ndarray)


def test_api_lists_shows_compares_and_runs_a_tool(repo, tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from pinneapple_core.service.jobs import JobQueue
    from pinneapple_studio import api, gallery
    monkeypatch.setattr(gallery, "_flow_rows", lambda: ({}, [], {}))
    q = JobQueue(tmp_path / "jobs.sqlite", app="studio-test", executor="thread")
    q.register("tool", runner.tool_job)
    q.register("gallery", runner.gallery_job)                     # the kinds of runner.queue()
    app = FastAPI()
    app.include_router(api.router(q), prefix="/api/studio")
    c = TestClient(app)
    s = c.get("/api/studio/summary").json()
    assert s["counts"]["category"]["executable"] >= 3 and s["gallery"]["by_kind"]["example"] == 1
    hits = c.get("/api/studio/tools", params={"q": "aleta", "category": "executable"}).json()
    assert hits["items"][0]["id"] == "pinneapple_demo.heat:fin_heat"
    card = c.get("/api/studio/tools/pinneapple_demo.heat:fin_heat").json()
    assert card["package_pt"]["objetivo"] == "Pacote de demonstração."
    cmp_ = c.get("/api/studio/compare", params={"ids": "pinneapple_demo.heat:fin_heat,pinneapple_demo.heat:FinStudy"})
    assert [x["name"] for x in cmp_.json()] == ["fin_heat", "FinStudy"]
    assert c.post("/api/studio/jobs", json={"kind": "tool", "params": {"tool": "pinneapple_demo.heat:apply_model"}}
                  ).status_code == 400                                           # composite: not run alone
    job = c.post("/api/studio/jobs", json={"kind": "tool", "params": {
        "tool": "pinneapple_demo.heat:fin_heat", "inputs": {"h": 10.0, "k": 2.0, "design": {"length": 0.5}}}})
    assert job.status_code == 202
    res = q.wait(job.json()["job_id"], timeout=120)
    assert res["status"] == "done", res
    assert res["result"]["result"] == 10.0 and res["result"]["evidence"]["outcome"] == "not_run"
    assert any(f["path"] == "result.json" for f in res["result"]["evidence"]["files"])
    blocked = c.post("/api/studio/jobs", json={"kind": "gallery", "params": {"entry": "example:fins"}})
    assert blocked.status_code in (202, 409)
    bad = c.post("/api/studio/jobs", json={"kind": "shell", "params": {}})
    assert bad.status_code == 400 and "tool or gallery" in bad.json()["detail"]


def test_api_refuses_a_job_kind_its_queue_does_not_run(repo, tmp_path, monkeypatch):
    """A kind the API knows but the queue was not given is a 400 with the registered kinds, not a 500."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from pinneapple_core.service.jobs import JobQueue
    from pinneapple_studio import api, gallery
    monkeypatch.setattr(gallery, "_flow_rows", lambda: ({}, [], {}))
    q = JobQueue(tmp_path / "jobs.sqlite", app="studio-test", executor="thread")
    q.register("tool", runner.tool_job)                           # no "gallery"
    # every module importable (as in CI, where cadquery is installed): example:fins is runnable, so only the
    # missing job kind can refuse it
    monkeypatch.setattr(R.importlib.util, "find_spec", lambda name: object())
    app = FastAPI()
    app.include_router(api.router(q), prefix="/api/studio")
    c = TestClient(app, raise_server_exceptions=False)
    assert c.get("/api/studio/gallery/example:fins").json()["blocked_by"] == []
    r = c.post("/api/studio/jobs", json={"kind": "gallery", "params": {"entry": "example:fins"}})
    assert r.status_code == 400, r.text
    assert "gallery" in r.json()["detail"] and "tool" in r.json()["detail"]


# ------------------------------------------------------------------------------------------------- real
def test_real_every_public_symbol_has_a_category():
    """No symbol of the library is left without a category (the classification never skips one)."""
    from pinneapple_studio import inventory
    inv = inventory.build(ROOT)
    n = 0
    for rec in inv["modules"].values():
        for kind, key in (("function", "functions"), ("class", "classes")):
            for sym in rec[key]:
                cat, why = C.classify(sym, rec, kind)
                assert cat in C.CATEGORIES and why, (rec["module"], sym["name"])
                n += 1
    assert n == inv["totals"]["public_functions"] + inv["totals"]["public_classes"]


@pytest.mark.skipif(not (ROOT / "docs" / "pt" / "_mapa" / "prosa").is_dir(), reason="no Portuguese map")
def test_real_prose_loads_for_every_package():
    from pinneapple_studio import prose
    p = prose.load(ROOT)
    assert len(p.packages) >= 30 and len(p.symbols) > 1000 and p.glossary


def test_exclusion_pattern_comes_from_outside_the_repository(monkeypatch, tmp_path):
    from pinneapple_studio import inventory
    monkeypatch.delenv("PINNEAPPLE_MAPA_EXCLUDE", raising=False)
    assert inventory.exclude_pattern(tmp_path).search("anything") is None          # nothing configured
    monkeypatch.setenv("PINNEAPPLE_MAPA_EXCLUDE", r"acme|\bxyz\b")
    assert inventory.exclude_pattern(tmp_path).search("the ACME case") and not inventory.exclude_pattern(
        tmp_path).search("xyzzy")
    monkeypatch.delenv("PINNEAPPLE_MAPA_EXCLUDE")
    f = tmp_path / "docs" / "pt" / "_mapa" / "exclude.local.txt"
    f.parent.mkdir(parents=True)
    f.write_text("# local only\nfoo\n")
    assert inventory.exclude_pattern(tmp_path).search("a Foo line")


def test_real_cli_dispatch(capsys):
    from pinneapple_check.cli import main
    with pytest.raises(SystemExit) as e:                                         # argparse exits after --help
        main(["studio", "--help"])
    assert e.value.code == 0 and "run-tool" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- coverage gate
def test_coverage_gate_ratchets(cat, repo, monkeypatch, tmp_path):
    from pinneapple_studio import coverage as COV
    from pinneapple_studio import smoke
    monkeypatch.setattr(COV, "BASELINE", tmp_path / "baseline.txt")
    monkeypatch.setattr(COV, "REASONS", tmp_path / "reasons.json")
    monkeypatch.setattr(smoke, "INPUTS", tmp_path / "inputs.json")
    gal = []
    rows = {r["id"]: r for r in COV.tool_rows(cat)}
    assert rows["pinneapple_demo.heat:FinStudy"]["state"] == "missing"            # runs with defaults, never ran
    assert "no inputs recorded" in rows["pinneapple_demo.heat:fin_heat"]["detail"]
    assert any("FinStudy" in p for p in COV.problems(cat, gal))
    # the baseline takes today's gaps; afterwards nothing new can enter
    COV.write_baseline(cat, gal)
    assert COV.problems(cat, gal) == []
    # a recorded run of the current code leaves the baseline: the stale line becomes a problem
    t = cat["tools"]["pinneapple_demo.heat:FinStudy"]
    (repo / "data" / "studio" / "tool_runs").mkdir(parents=True)
    (repo / "data" / "studio" / "tool_runs" / "pinneapple_demo.json").write_text(json.dumps(
        {t["id"]: {"ok": True, "code_hash": t["code_hash"], "inputs": {}, "returned": "list", "seconds": 0.1}}))
    assert COV.tool_rows(cat)[[r["id"] for r in COV.tool_rows(cat)].index(t["id"])]["state"] == "ran"
    assert any("now ran" in p for p in COV.problems(cat, gal))
    # a declared reason counts; a side-effect name is a reason by rule
    (tmp_path / "reasons.json").write_text(json.dumps({"pinneapple_demo.heat": "needs a wind tunnel"}))
    assert {r["state"] for r in COV.tool_rows(cat) if r["package"] == "pinneapple_demo"} <= {"ran", "reason"}
    assert COV.declared_reason({"id": "m:download_data", "module": "m", "name": "download_data"}, {})
    md = COV.markdown(cat, gal)
    assert "executable" in md and "| tool | state | detail |" in md
    row = COV.record_history(cat, gal, repo)
    assert row["baseline"] == len(COV.baseline()) and COV.history(repo)[-1] == row
    assert "The baseline over time" in COV.markdown(cat, gal)


def test_smoke_run_records_a_tool(cat, repo, monkeypatch):
    from pinneapple_studio import smoke
    # The child runs `python -m pinneapple_studio.smoke` in a disposable copy of the fixture repo, which has no
    # pinneapple_studio of its own: it finds the runner the way the house workflow does, through PYTHONPATH. A test
    # run launched without one (plain `pytest` from the checkout) would otherwise need the package pip-installed.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (os.environ.get("PYTHONPATH"), str(ROOT)) if p))
    stats = smoke.record(cat, ids=["pinneapple_demo.heat:FinStudy"], log=lambda *a: None)
    assert stats == {"batches": 1, "tools": 1, "ok": 1, "failed": 0, "writes": 0}
    rec = smoke.read_runs(repo)["pinneapple_demo.heat:FinStudy"]
    assert rec["ok"] and rec["returned"] == "list" and rec["code_hash"] == cat["tools"]["pinneapple_demo.heat:FinStudy"]["code_hash"]


def test_example_rows_say_why(repo, monkeypatch):
    from pinneapple_studio import coverage as COV
    from pinneapple_studio import gallery
    monkeypatch.setattr(gallery, "_flow_rows", lambda: ({}, [], {}))
    monkeypatch.setattr(R.importlib.util, "find_spec", lambda name: None if name == "cadquery" else object())
    rows = COV.example_rows(gallery.entries(repo), repo)
    assert rows == [{"id": "example:fins", "title": "Fins", "state": "needs",
                     "how": 'cadquery: `pip install -e ".[cad]"`'}]


def test_smoke_marks_a_tool_that_writes_into_the_checkout(tmp_path, monkeypatch):
    """A tool run in a disposable git checkout that writes there is recorded with the files, and the copy is
    restored for the next tool."""
    import subprocess as sp

    from pinneapple_studio import smoke
    r = tmp_path / "co"
    _w(r / "pkg_w.py", "def touch(n: int = 1):\n    open('MARK.txt', 'w').write('x')\n    return n\n")
    sp.run(["git", "init", "-q", str(r)], check=True)
    sp.run(["git", "-C", str(r), "add", "."], check=True)
    sp.run(["git", "-C", str(r), "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "x"], check=True)
    monkeypatch.chdir(r)                                     # the tool writes in its working folder: the copy
    monkeypatch.setenv("PINNEAPPLE_SMOKE_COPY", str(r))
    monkeypatch.syspath_prepend(str(r))
    spec = tmp_path / "todo.json"
    spec.write_text(json.dumps([[{"id": "pkg_w:touch", "kind": "function", "name": "touch", "module": "pkg_w",
                                  "methods": [], "form": {"properties": {}}}, {}]]))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        smoke.child([str(spec)])
    rec = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rec["ok"] and rec["changes_files"] == ["MARK.txt"]
    assert not (r / "MARK.txt").exists()                     # restored


def test_inputs_are_harvested_from_calls_with_literals(cat, repo):
    from pinneapple_studio import inputs
    found = inputs.harvest(cat, repo, hub=False)
    assert found["pinneapple_demo.heat:mean_temperature"] == {"inputs": {"T": [1.0, 3.0]},
                                                              "source": "tests/test_heat.py:10"}
    assert "pinneapple_demo.heat:fin_heat" not in found        # FinDesign(1.0) is not a literal
    src = "import numpy as np\nimport pytest\nfrom pinneapple_demo.heat import mean_temperature as mt\n" \
          "def test_x():\n    t = np.linspace(0, 1, 3)\n    mt(t)\n    with pytest.raises(ValueError):\n        mt(None)\n"
    calls = inputs.calls_in(src)
    assert calls == [("pinneapple_demo.heat:mean_temperature", 6, [[0.0, 0.5, 1.0]], {})]


def test_gallery_shows_the_commands_of_the_readme(tmp_path):
    from pinneapple_studio.gallery import run_commands
    _w(tmp_path / "README.md", "# R\n\n```bash\npython examples/r/run.py --part elm\n```\n\n```python\nimport x\n```\n")
    assert run_commands(tmp_path, tmp_path) == ["python examples/r/run.py --part elm"]


def test_catalog_builds_without_the_git_program(repo, monkeypatch, tmp_path):
    """A source tarball in an image without git (the Engineering API's build) still gives a catalog."""
    from pinneapple_studio import catalog
    empty = tmp_path / "no-git-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    cat = catalog.build(repo)
    assert cat["tools"]


def test_outputs_known_answers():
    """Outputs come from the code: the docstring's Returns (numpy or Google, unit in brackets), a NamedTuple or
    dataclass annotation, the module's X_OUTPUTS, or nothing."""
    from pinneapple_studio.outputs import outputs
    nothing = lambda name: None  # noqa: E731
    numpy_doc = "Time constant.\n\nReturns\n-------\ntau : float [s]\n    Time constant of the circuit.\n"
    assert outputs({"name": "f", "doc": numpy_doc, "returns": "float"}, None, nothing) == (
        [{"name": "tau", "type": "float", "unit": "s", "description": "Time constant of the circuit."}], "docstring")
    assert outputs({"name": "f", "doc": "Nothing said.", "returns": ""}, None, nothing) == ([], "none")
    google = "Period.\n\nArgs:\n    x (float): in.\n\nReturns:\n    float [s]: the period.\n"
    assert outputs({"name": "f", "doc": google, "returns": ""}, None, nothing)[0] == [
        {"name": "", "type": "float", "unit": "s", "description": "the period."}]
    two = ("Returns\n-------\nu : numpy.ndarray [m/s]\n    velocity in [0, 1]\np : list[float] [Pa]\n    pressure\n\n"
           "Example::\n\n    u, p = f()\n")
    assert [(o["name"], o["type"], o["unit"]) for o in outputs({"name": "f", "doc": two}, None, nothing)[0]] == [
        ("u", "numpy.ndarray", "m/s"), ("p", "list[float]", "Pa")]
    interval = "Returns\n-------\ntorch.Tensor\n    Scaled to the [0, 1] interval.\n"
    assert outputs({"name": "f", "doc": interval}, None, nothing)[0][0]["unit"] == ""
    res = {"name": "Res", "bases": ["NamedTuple"], "decorators": [], "doc": "Attributes\n----------\ntau : float [s]\n",
           "params": [{"name": "tau", "ann": "float"}, {"name": "gain", "ann": "float"}]}
    rows, src = outputs({"name": "f", "doc": "", "returns": "Res"}, None, lambda n: res if n == "Res" else None)
    assert src == "annotation" and [(o["name"], o["unit"]) for o in rows] == [("tau", "s"), ("gain", "")]
    assert outputs({"name": "f", "doc": "", "returns": "None"}, None, nothing) == ([], "annotation")
    assert outputs({"name": "f", "doc": numpy_doc}, {"f": [{"name": "q", "unit": "W"}]}, nothing) == (
        [{"name": "q", "type": "", "unit": "W", "description": ""}], "declared")


def test_grouped_numpy_names_share_type_unit_and_description():
    from pinneapple_studio.outputs import from_docstring
    doc = "Attributes\n----------\nsigma_u, sigma_w : float [m/s]\n    RMS gusts.\nmodel : str\n    form\n"
    assert from_docstring(doc, "attributes") == [
        {"name": "sigma_u", "type": "float", "unit": "m/s", "description": "RMS gusts."},
        {"name": "sigma_w", "type": "float", "unit": "m/s", "description": "RMS gusts."},
        {"name": "model", "type": "str", "unit": "", "description": "form"}]
    assert from_docstring("Returns\n-------\nf(x, y) : float\n")[0]["name"] == "f(x, y)"   # not a list of names


# units written in the code of the tools the gallery's examples use (docstring Returns / Attributes), read back
UNITS = {
    "pinneapple_simulation.electromagnetics.machines.drive:wltc_class3b": [("t", "s"), ("v", "m/s")],
    "pinneapple_simulation.electromagnetics.machines.drive:prius_phase_resistance": [("R", "ohm"), ("info", "")],
    "pinneapple_simulation.electromagnetics.machines.robustness:skewed_torque": [("T", "N m")],
    "pinneapple_simulation.electromagnetics.machines.thermal:intrinsic_coercivity": [("Hcj", "A/m")],
    "pinneapple_simulation.electromagnetics.postprocess:back_emf": [("e", "V")],
    "pinneapple_simulation.numerical_solvers.lbm_tunnel:drag_sphere_schiller_naumann": [("Cd", "-")],
    "pinneapple_simulation.numerical_solvers.nonlinear_beam_fem:cantilever_frequency_roots": [("beta_L", "-")],
    "pinneapple_simulation.numerical_solvers.plane_stress_fem:heywood_kt_net": [("Kt", "-")],
}


def _doc_of(tool_id: str, cls: bool = False) -> str:
    """The docstring of a library symbol, read from its source (no import, so no optional dependency)."""
    import ast
    module, _, name = tool_id.partition(":")
    tree = ast.parse((ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
    kind = ast.ClassDef if cls else (ast.FunctionDef, ast.AsyncFunctionDef)
    return next(ast.get_docstring(n) for n in tree.body if isinstance(n, kind) and n.name == name)


def test_declared_output_units_are_read_from_the_code():
    from pinneapple_studio.outputs import from_docstring
    for tid, want in UNITS.items():
        assert [(o["name"], o["unit"]) for o in from_docstring(_doc_of(tid))] == want, tid
    spec = {o["name"]: o["unit"] for o in from_docstring(
        _doc_of("pinneapple_simulation.flight.turbulence:TurbulenceSpec", cls=True), "attributes")}
    assert spec["sigma_u"] == spec["sigma_w"] == "m/s" and spec["L_u"] == "m" and spec["model"] == ""


def test_every_tool_has_outputs_and_their_source(cat):
    from pinneapple_studio.outputs import SOURCES
    assert all(t["outputs_source"] in SOURCES and isinstance(t["outputs"], list) for t in cat["tools"].values())


def test_outputs_helpers_on_literals():
    """The section reader, the record-class test and the class finder, called the way a form would."""
    from pinneapple_studio.catalog import make_class_finder
    from pinneapple_studio.outputs import from_docstring, is_record_class
    assert from_docstring("Returns\n-------\ntau : float [s]\n    time constant\n") == [
        {"name": "tau", "type": "float", "unit": "s", "description": "time constant"}]
    assert is_record_class({"name": "Res", "bases": ["NamedTuple"], "decorators": []})
    assert not is_record_class({"name": "Solver", "bases": ["object"], "decorators": []})
    finder = make_class_finder({"modules": {"m": {"module": "m", "classes": [{"name": "Res"}], "imports": []}}})
    assert finder({"module": "m", "classes": [], "imports": ["m:Res"]})("Res") == {"name": "Res"}


def test_examples_launched_with_torchrun_get_one_process(tmp_path):
    """A recorded run starts a script with python, or with torchrun when its docstring launches it that way."""
    import sys

    from pinneapple_studio.coverage import _launcher
    plain, ddp = tmp_path / "01_plain.py", tmp_path / "05_ddp.py"
    plain.write_text('"""Run: python 01_plain.py"""\n')
    ddp.write_text('"""DDP.\n\n    torchrun --standalone --nproc_per_node=2 examples/x/05_ddp.py\n"""\n')
    assert _launcher(plain) == [sys.executable]
    assert _launcher(ddp) == [sys.executable, "-m", "pinneapple_studio.loopback", "torch.distributed.run",
                             "--standalone", "--nproc_per_node=1"]


def test_recorded_runs_start_each_script_once():
    from pinneapple_studio.coverage import _scripts_to_run
    viz = ["examples/v/__init__.py", "examples/v/run_all.py", "examples/v/viz_01.py", "examples/v/viz_02.py"]
    assert _scripts_to_run(viz) == ["examples/v/viz_01.py", "examples/v/viz_02.py"]
    assert _scripts_to_run(["examples/w/run_all.py"]) == ["examples/w/run_all.py"]


def test_declared_input_ranges_become_form_limits(repo):
    """``fn.x_ranges = {...}`` at module level gives the form's minimum / maximum, read without importing."""
    from pinneapple_studio import catalog
    _w(repo / "pinneapple_demo" / "reactor.py", '''
        """Ideal reactor."""
        import math


        def conversion(k: float, tau: float = 10.0, order: int = 1) -> float:
            """Conversion of a first-order reaction."""
            return -math.expm1(-k * tau)


        conversion.x_ranges = {"k": (0.0, 10.0), "tau": (None, 1e4), "missing": (0, 1), "order": "bad"}
        ''')
    tool = catalog.build(repo)["tools"]["pinneapple_demo.reactor:conversion"]
    props = tool["form"]["properties"]
    assert (props["k"]["minimum"], props["k"]["maximum"], props["k"]["x-ranges-source"]) == (0.0, 10.0, "declared")
    assert "minimum" not in props["tau"] and props["tau"]["maximum"] == 1e4
    assert "minimum" not in props["order"] and "x-ranges-source" not in props["order"]
    assert tool["form_problems"] == ["x_ranges names missing, which is not a numeric input of the form"]


def test_default_outside_the_declared_range_is_a_form_problem():
    from pinneapple_studio import classify as Cl
    schema = {"properties": {"tau": {"type": "number", "default": 20.0}}, "required": []}
    Cl.apply_ranges(schema, {"tau": [0.0, 10.0]})
    assert Cl.valid_form(schema) == ["default of tau is outside its declared range"]


def test_inputs_read_a_class_built_from_keyword_literals_as_a_nested_form():
    import ast

    from pinneapple_studio.inputs import _literal
    assert _literal(ast.parse("Windkessel(Rp=1e8, C=1e-8)", mode="eval").body) == (True, {"Rp": 1e8, "C": 1e-8})
    assert _literal(ast.parse("Windkessel(1e8, 1e-8)", mode="eval").body)[0] is False
    assert _literal(ast.parse("make(Rp=1.0)", mode="eval").body)[0] is False


def test_inputs_follow_a_module_imported_by_name():
    from pinneapple_studio.inputs import calls_in
    src = "import numpy as np\nfrom pinneapple_x.sub import mod\n\ndef test_a():\n    mod.f(np.array([1.0, 2.0]), k=3)\n"
    assert calls_in(src) == [("pinneapple_x.sub.mod:f", 5, [[1.0, 2.0]], {"k": 3})]


def test_a_name_imported_through_the_package_that_re_exports_it_counts(repo):
    """``from pkg import f`` where ``pkg/__init__`` does ``from .impl import f`` calls the same object as
    ``from pkg.impl import f``. A module that merely imports the name, without being an ancestor, does not count."""
    from pinneapple_studio import catalog
    _w(repo / "pinneapple_demo" / "sub" / "__init__.py", "from .impl import reexported\n")
    _w(repo / "pinneapple_demo" / "sub" / "impl.py", '''
        def reexported(x: float) -> float:
            return 2 * x


        def not_reexported(x: float) -> float:
            return 3 * x
    ''')
    _w(repo / "pinneapple_demo" / "other.py", "from pinneapple_demo.sub.impl import not_reexported\n")
    _w(repo / "tests" / "test_sub.py", '''
        from pinneapple_demo.sub import reexported
        from pinneapple_demo.other import not_reexported


        def test_both():
            assert reexported(1.0) == 2.0 and not_reexported(1.0) == 3.0
    ''')
    t = catalog.build(repo)["tools"]
    assert t["pinneapple_demo.sub.impl:reexported"]["status"] == "tested"
    assert t["pinneapple_demo.sub.impl:not_reexported"]["status"] == "discovered"   # other.py is not an ancestor


def test_core_coverage_counts_core_tools_and_lists_what_is_left(cat):
    from pinneapple_studio import coverage
    tools = {k: {**v, "stability": "experimental"} for k, v in cat["tools"].items()}
    tools["pinneapple_demo.heat:fin_heat"] = {**tools["pinneapple_demo.heat:fin_heat"], "stability": "core"}
    tools["pinneapple_demo.heat:FinStudy"] = {**tools["pinneapple_demo.heat:FinStudy"], "stability": "core"}
    c = coverage.core({**cat, "tools": tools})
    assert c["tools"] == 2 and c["status"] == {"discovered": 1, "verified": 1}
    assert c["discovered_modules"] == 1 and c["worst"] == {"pinneapple_demo.heat": ["FinStudy"]}


def test_a_table_driven_test_names_the_symbol_it_exercises(tmp_path):
    """#1882: a symbol a default test exercises through a table is not "found in the code".

    The four integral presets are imported by name and held in a module-level ``FACTORIES`` dict, so
    every test body says ``FACTORIES[name]()`` and never mentions the factory again. Read as calls
    only, that is indistinguishable from nobody testing them."""
    from pinneapple_studio import catalog as C

    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_table.py").write_text(
        "from pkg.factories import alpha, beta\n"
        "\n"
        "FACTORIES = {'alpha': alpha, 'beta': beta}\n"
        "\n"
        "\n"
        "def test_each_factory_builds():\n"
        "    for name in FACTORIES:\n"
        "        assert FACTORIES[name]() is not None\n",
        encoding="utf-8",
    )
    test = C.scan_tests(root)[0]
    assert {"alpha", "beta"} <= test.header, "a module-level table holds the names the test exercises"
    assert not ({"alpha", "beta"} & test.calls), "and the body never calls them by name"

    named = [{"kind": "named", "path": "tests/test_table.py", "line": 6,
              "name": "test_each_factory_builds", "runs_by_default": True}]
    status, reason = C._status(named)
    assert status == "named" and "never called by name" in reason

    # The ladder still holds around it: a direct call outranks a mention, and no evidence is still discovered.
    called = named + [{"kind": "test", "path": "tests/t.py", "line": 1, "name": "t", "runs_by_default": True}]
    assert C._status(called)[0] == "tested"
    assert C._status([])[0] == "discovered"
    assert C._status([{"kind": "named", "path": "t.py", "line": 1, "name": "t",
                       "runs_by_default": False}])[0] == "discovered", "a slow (opt-in) test is not default evidence"
    assert "named" in C.STATUS_RULES and "named" in __import__("pinneapple_studio.taxonomy",
                                                              fromlist=["MATURITY"]).MATURITY


def test_call_tool_and_smoke_child_handle_positional_only_params(tmp_path, monkeypatch):
    from pinneapple_studio import smoke

    def _fn(name: str, /, scale: float = 2.0, *, flag: bool = False, **extra):
        return (name, scale, flag, extra)

    assert runner.call_tool(_fn, {"name": "pipe", "scale": 3.0, "Re": 45000.0}) == (
        "pipe",
        3.0,
        False,
        {"Re": 45000.0},
    )

    def _two_pos(first: int = 10, second: int = 20, /):
        return first + second

    assert runner.call_tool(_two_pos, {"second": 5}) == 15

    pkg = tmp_path / "pkg_pos"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "def run_pos(name: str, /, *, flag: bool = False, **kw):\n"
        "    return {'name': name, 'flag': flag, 'kw': kw}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = tmp_path / "todo.json"
    spec.write_text(json.dumps([[{
        "id": "pkg_pos.mod:run_pos",
        "kind": "function",
        "name": "run_pos",
        "module": "pkg_pos.mod",
        "methods": [],
        "form": {"properties": {"name": {"type": "string"}, "flag": {"type": "boolean"}}, "required": ["name"]},
    }, {"name": "pipe.friction_factor", "Re": 45000.0}]]))
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        smoke.child([str(spec)])
    rec = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rec["ok"] and rec["returned"] == "dict"


def test_smoke_record_filters_by_module_prefix(cat, repo, monkeypatch):
    from pinneapple_studio import smoke

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (os.environ.get("PYTHONPATH"), str(ROOT)) if p))
    sub = {
        **cat,
        "tools": {
            "pinneapple_demo.heat:FinStudy": cat["tools"]["pinneapple_demo.heat:FinStudy"],
            "pinneapple_demo.other:noop": {
                **cat["tools"]["pinneapple_demo.heat:FinStudy"],
                "id": "pinneapple_demo.other:noop",
                "module": "pinneapple_demo.other",
                "name": "noop",
            },
        },
    }
    stats = smoke.record(sub, package="pinneapple_demo.heat", log=lambda *a: None)
    assert stats["tools"] == 1 and stats["ok"] == 1
    runs = smoke.read_runs(repo)
    assert "pinneapple_demo.heat:FinStudy" in runs and "pinneapple_demo.other:noop" not in runs


def test_smoke_clean_job_env_prefers_copy_src_over_parent_pythonpath(tmp_path, monkeypatch):
    import subprocess as sp

    from pinneapple_studio import smoke

    parent = tmp_path / "parent"
    copy = tmp_path / "copy"
    _w(parent / "src" / "pkg_two_tree" / "__init__.py", "def probe():\n    raise RuntimeError('imported parent tree')\n")
    _w(copy / "src" / "pkg_two_tree" / "__init__.py", "def probe():\n    return 'copy'\n")

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(parent / "src"), str(ROOT / "src")]))
    env = smoke.clean_job_env(copy)
    spec = tmp_path / "todo.json"
    spec.write_text(json.dumps([[{
        "id": "pkg_two_tree:probe",
        "kind": "function",
        "name": "probe",
        "module": "pkg_two_tree",
        "methods": [],
        "form": {"properties": {}},
    }, {}]]))
    out = sp.run(
        [sys.executable, "-m", "pinneapple_studio.smoke", str(spec)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    assert rec["ok"] and rec["returned"] == "str", rec


def test_analysis_modules_smoke_coverage():
    from pinneapple_studio import catalog
    from pinneapple_studio import coverage as COV

    reasons = COV.reasons()
    assert "pinneapple_core.analysis" not in reasons
    assert "pinneapple_physics.closed_form.analyses" not in reasons
    assert {
        "pinneapple_core.analysis.registry:analysis",
        "pinneapple_core.analysis.registry:unregister_analysis",
        "pinneapple_core.analysis.text:use_language",
    } <= set(reasons)

    cat = catalog.load()
    rows = {r["id"]: r for r in COV.tool_rows(cat)}
    for mod in ("pinneapple_core.analysis", "pinneapple_physics.closed_form.analyses"):
        mod_rows = [
            r for tid, r in rows.items()
            if cat["tools"][tid]["module"] == mod or cat["tools"][tid]["module"].startswith(mod + ".")
        ]
        assert mod_rows
        for r in mod_rows:
            if r["id"] in reasons:
                assert r["state"] == "reason", r
            else:
                assert r["state"] == "ran", r
